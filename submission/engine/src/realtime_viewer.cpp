#include "realtime_viewer.h"

#ifdef _WIN32

#ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#    define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>

namespace
{
struct Float3
{
    float x, y, z;
    Float3() : x(0.0f), y(0.0f), z(0.0f) {}
    Float3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}
};

Float3 operator+(const Float3 &a, const Float3 &b) { return Float3(a.x + b.x, a.y + b.y, a.z + b.z); }
Float3 operator-(const Float3 &a, const Float3 &b) { return Float3(a.x - b.x, a.y - b.y, a.z - b.z); }
Float3 operator*(const Float3 &a, float s) { return Float3(a.x * s, a.y * s, a.z * s); }

float dot3(const Float3 &a, const Float3 &b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

Float3 cross3(const Float3 &a, const Float3 &b)
{
    return Float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}

Float3 normalize3(const Float3 &v)
{
    const float len2 = dot3(v, v);
    if(len2 <= 1e-12f) return Float3(0.0f, 0.0f, 1.0f);
    const float inv = 1.0f / std::sqrt(len2);
    return v * inv;
}

struct OrbitState
{
    uint32_t width  = 513;
    uint32_t height = 385;
    float initial_viewmat[16] = {0.0f};
    float current_viewmat[16] = {0.0f};
    Float3 target;
    float yaw    = 0.0f;
    float pitch  = 0.0f;
    float radius = 3.0f;
    Float3 init_target;
    float init_yaw    = 0.0f;
    float init_pitch  = 0.0f;
    float init_radius = 3.0f;

    bool dragging_left  = false;
    bool dragging_right = false;
    int last_mouse_x    = 0;
    int last_mouse_y    = 0;

    std::string base_title;
    std::string screenshot_path;
    bool save_requested = false;
    bool running        = true;
};

void sync_viewmat_from_orbit(OrbitState &s)
{
    const float cp = std::cos(s.pitch);
    const float sp = std::sin(s.pitch);
    const float cy = std::cos(s.yaw);
    const float sy = std::sin(s.yaw);

    const Float3 eye(
        s.target.x + s.radius * cp * sy,
        s.target.y + s.radius * sp,
        s.target.z - s.radius * cp * cy);

    const Float3 forward = normalize3(s.target - eye);
    const Float3 world_up(0.0f, -1.0f, 0.0f);
    Float3 right = cross3(forward, world_up);
    if(dot3(right, right) < 1e-8f) right = Float3(1.0f, 0.0f, 0.0f);
    right = normalize3(right);
    const Float3 down = normalize3(cross3(forward, right));

    s.current_viewmat[0]  = right.x;   s.current_viewmat[1]  = right.y;   s.current_viewmat[2]  = right.z;   s.current_viewmat[3]  = -dot3(right, eye);
    s.current_viewmat[4]  = down.x;    s.current_viewmat[5]  = down.y;    s.current_viewmat[6]  = down.z;    s.current_viewmat[7]  = -dot3(down, eye);
    s.current_viewmat[8]  = forward.x; s.current_viewmat[9]  = forward.y; s.current_viewmat[10] = forward.z; s.current_viewmat[11] = -dot3(forward, eye);
    s.current_viewmat[12] = 0.0f;      s.current_viewmat[13] = 0.0f;      s.current_viewmat[14] = 0.0f;      s.current_viewmat[15] = 1.0f;
}

void init_orbit_from_viewmat(OrbitState &s, const ViewerInit &init)
{
    for(int i = 0; i < 16; ++i)
    {
        s.initial_viewmat[i] = init.viewmat[i];
        s.current_viewmat[i] = init.viewmat[i];
    }

    const float tx = init.viewmat[3], ty = init.viewmat[7], tz = init.viewmat[11];
    const Float3 eye(
        -(init.viewmat[0] * tx + init.viewmat[4] * ty + init.viewmat[8] * tz),
        -(init.viewmat[1] * tx + init.viewmat[5] * ty + init.viewmat[9] * tz),
        -(init.viewmat[2] * tx + init.viewmat[6] * ty + init.viewmat[10] * tz));

    const Float3 forward(init.viewmat[8], init.viewmat[9], init.viewmat[10]);
    if(init.use_custom_target)
    {
        s.target = Float3(init.target[0], init.target[1], init.target[2]);
    }
    else
    {
        const Float3 diff_g = Float3(init.target[0], init.target[1], init.target[2]) - eye;
        const float dist    = (std::max)(1.0f, std::sqrt(dot3(diff_g, diff_g)));
        s.target = eye + forward * dist;
    }

    const Float3 offset = eye - s.target;
    s.radius = (std::max)(0.05f, std::sqrt(dot3(offset, offset)));
    const float sin_p = (std::min)(0.999f, (std::max)(-0.999f, offset.y / s.radius));
    s.pitch = std::asin(sin_p);
    s.yaw   = std::atan2(offset.x, -offset.z);

    s.init_target = s.target;
    s.init_yaw    = s.yaw;
    s.init_pitch  = s.pitch;
    s.init_radius = s.radius;
}

void write_ppm_rgb(const std::string &path, const std::vector<float> &rgb, uint32_t width, uint32_t height)
{
    std::ofstream out(path.c_str(), std::ios::binary);
    if(!out) throw std::runtime_error("Failed to open screenshot output: " + path);
    out << "P6\n" << width << " " << height << "\n255\n";
    for(std::size_t i = 0; i < rgb.size(); ++i)
    {
        const float v = (std::min)(1.0f, (std::max)(0.0f, rgb[i]));
        out.put(static_cast<char>(v * 255.0f + 0.5f));
    }
    if(!out) throw std::runtime_error("Failed to write screenshot output: " + path);
}

LRESULT CALLBACK viewer_wnd_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp)
{
    OrbitState *state = reinterpret_cast<OrbitState *>(GetWindowLongPtrA(hwnd, GWLP_USERDATA));
    switch(msg)
    {
    case WM_CLOSE:
        if(state) state->running = false;
        DestroyWindow(hwnd);
        return 0;
    case WM_DESTROY:
        if(state) state->running = false;
        PostQuitMessage(0);
        return 0;
    case WM_ERASEBKGND:
        return 1;
    case WM_LBUTTONDOWN:
        if(state)
        {
            SetCapture(hwnd);
            state->dragging_left = true;
            state->last_mouse_x  = static_cast<short>(LOWORD(lp));
            state->last_mouse_y  = static_cast<short>(HIWORD(lp));
        }
        return 0;
    case WM_LBUTTONUP:
        if(state)
        {
            state->dragging_left = false;
            if(!state->dragging_right) ReleaseCapture();
        }
        return 0;
    case WM_RBUTTONDOWN:
        if(state)
        {
            SetCapture(hwnd);
            state->dragging_right = true;
            state->last_mouse_x   = static_cast<short>(LOWORD(lp));
            state->last_mouse_y   = static_cast<short>(HIWORD(lp));
        }
        return 0;
    case WM_RBUTTONUP:
        if(state)
        {
            state->dragging_right = false;
            if(!state->dragging_left) ReleaseCapture();
        }
        return 0;
    case WM_MOUSEMOVE:
        if(state && (state->dragging_left || state->dragging_right))
        {
            const int x  = static_cast<short>(LOWORD(lp));
            const int y  = static_cast<short>(HIWORD(lp));
            const int dx = x - state->last_mouse_x;
            const int dy = y - state->last_mouse_y;
            state->last_mouse_x = x;
            state->last_mouse_y = y;

            if(state->dragging_left)
            {
                state->yaw   += static_cast<float>(dx) * 0.0055f;
                state->pitch -= static_cast<float>(dy) * 0.0055f;
                state->pitch  = (std::min)(1.50f, (std::max)(-1.50f, state->pitch));
            }
            if(state->dragging_right)
            {
                state->radius *= std::exp(static_cast<float>(dy) * 0.006f);
                state->radius  = (std::min)(1000.0f, (std::max)(0.05f, state->radius));
            }
            sync_viewmat_from_orbit(*state);
        }
        return 0;
    case WM_MOUSEWHEEL:
        if(state)
        {
            const short delta = GET_WHEEL_DELTA_WPARAM(wp);
            state->radius *= std::exp(-static_cast<float>(delta) / 120.0f * 0.12f);
            state->radius  = (std::min)(1000.0f, (std::max)(0.05f, state->radius));
            sync_viewmat_from_orbit(*state);
        }
        return 0;
    case WM_KEYDOWN:
        if(state)
        {
            if(wp == VK_ESCAPE)
            {
                state->running = false;
                PostMessageA(hwnd, WM_CLOSE, 0, 0);
            }
            else if(wp == 'R')
            {
                state->target = state->init_target;
                state->yaw    = state->init_yaw;
                state->pitch  = state->init_pitch;
                state->radius = state->init_radius;
                for(int i = 0; i < 16; ++i) state->current_viewmat[i] = state->initial_viewmat[i];
            }
            else if(wp == 'P')
            {
                state->save_requested = true;
            }
        }
        return 0;
    default:
        return DefWindowProcA(hwnd, msg, wp, lp);
    }
}

void update_keyboard_orbit(OrbitState &state, float dt)
{
    const bool shift = (GetAsyncKeyState(VK_SHIFT) & 0x8000) != 0;
    const float spd  = (shift ? 2.5f : 1.0f) * dt;
    bool changed     = false;

    if((GetAsyncKeyState('W') & 0x8000) || (GetAsyncKeyState(VK_UP) & 0x8000))    { state.radius *= std::exp(-1.5f * spd); changed = true; }
    if((GetAsyncKeyState('S') & 0x8000) || (GetAsyncKeyState(VK_DOWN) & 0x8000))  { state.radius *= std::exp( 1.5f * spd); changed = true; }
    if((GetAsyncKeyState('D') & 0x8000) || (GetAsyncKeyState(VK_RIGHT) & 0x8000)) { state.yaw    += 1.2f * spd; changed = true; }
    if((GetAsyncKeyState('A') & 0x8000) || (GetAsyncKeyState(VK_LEFT) & 0x8000))  { state.yaw    -= 1.2f * spd; changed = true; }
    if(GetAsyncKeyState('E') & 0x8000) { state.pitch -= 1.2f * spd; changed = true; }
    if(GetAsyncKeyState('Q') & 0x8000) { state.pitch += 1.2f * spd; changed = true; }

    if(changed)
    {
        state.radius = (std::min)(1000.0f, (std::max)(0.05f, state.radius));
        state.pitch  = (std::min)(1.50f, (std::max)(-1.50f, state.pitch));
        sync_viewmat_from_orbit(state);
    }
}
} // namespace

void run_realtime_viewer(const ViewerInit &init, const RenderRgbCallback &render_cb)
{
    OrbitState state;
    state.width           = init.width;
    state.height          = init.height;
    state.base_title      = init.title;
    state.screenshot_path = init.screenshot_path;
    init_orbit_from_viewmat(state, init);

    const char *kClassName = "Simple3DGSViewerClass";
    WNDCLASSA wc = {};
    wc.lpfnWndProc   = viewer_wnd_proc;
    wc.hInstance     = GetModuleHandleA(nullptr);
    wc.hCursor       = LoadCursor(nullptr, IDC_ARROW);
    wc.lpszClassName = kClassName;
    RegisterClassA(&wc);

    RECT rect = {0, 0, static_cast<LONG>(init.width), static_cast<LONG>(init.height)};
    AdjustWindowRect(&rect, WS_OVERLAPPEDWINDOW, FALSE);

    HWND hwnd = CreateWindowExA(
        0, kClassName, init.title.c_str(), WS_OVERLAPPEDWINDOW | WS_VISIBLE,
        CW_USEDEFAULT, CW_USEDEFAULT, rect.right - rect.left, rect.bottom - rect.top,
        nullptr, nullptr, wc.hInstance, nullptr);
    if(!hwnd) throw std::runtime_error("Failed to create Win32 viewer window");

    SetWindowLongPtrA(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(&state));

    BITMAPINFO bmi = {};
    bmi.bmiHeader.biSize        = sizeof(BITMAPINFOHEADER);
    bmi.bmiHeader.biWidth       = static_cast<LONG>(init.width);
    bmi.bmiHeader.biHeight      = -static_cast<LONG>(init.height);
    bmi.bmiHeader.biPlanes      = 1;
    bmi.bmiHeader.biBitCount    = 32;
    bmi.bmiHeader.biCompression = BI_RGB;

    std::vector<float> rgb;
    std::vector<uint8_t> bgra(static_cast<std::size_t>(init.width) * init.height * 4);

    typedef std::chrono::steady_clock Clock;
    Clock::time_point last_time = Clock::now();
    Clock::time_point fps_time  = last_time;
    int fps_frames              = 0;

    MSG msg = {};
    while(state.running)
    {
        while(PeekMessageA(&msg, nullptr, 0, 0, PM_REMOVE))
        {
            if(msg.message == WM_QUIT) { state.running = false; break; }
            TranslateMessage(&msg);
            DispatchMessageA(&msg);
        }
        if(!state.running) break;

        const Clock::time_point now = Clock::now();
        const float dt              = std::chrono::duration<float>(now - last_time).count();
        last_time                   = now;

        update_keyboard_orbit(state, dt);

        render_cb(state.current_viewmat, rgb);

        if(state.save_requested)
        {
            state.save_requested = false;
            write_ppm_rgb(state.screenshot_path, rgb, init.width, init.height);
        }

        const std::size_t pixel_count = static_cast<std::size_t>(init.width) * init.height;
        for(std::size_t i = 0; i < pixel_count; ++i)
        {
            const float r = (std::min)(1.0f, (std::max)(0.0f, rgb[i * 3 + 0]));
            const float g = (std::min)(1.0f, (std::max)(0.0f, rgb[i * 3 + 1]));
            const float b = (std::min)(1.0f, (std::max)(0.0f, rgb[i * 3 + 2]));
            bgra[i * 4 + 0] = static_cast<uint8_t>(b * 255.0f + 0.5f);
            bgra[i * 4 + 1] = static_cast<uint8_t>(g * 255.0f + 0.5f);
            bgra[i * 4 + 2] = static_cast<uint8_t>(r * 255.0f + 0.5f);
            bgra[i * 4 + 3] = 255;
        }

        HDC hdc = GetDC(hwnd);
        RECT client = {};
        GetClientRect(hwnd, &client);
        SetStretchBltMode(hdc, COLORONCOLOR);
        StretchDIBits(
            hdc, 0, 0, client.right - client.left, client.bottom - client.top,
            0, 0, static_cast<int>(init.width), static_cast<int>(init.height),
            bgra.data(), &bmi, DIB_RGB_COLORS, SRCCOPY);
        ReleaseDC(hwnd, hdc);

        ++fps_frames;
        const double fps_elapsed = std::chrono::duration<double>(now - fps_time).count();
        if(fps_elapsed >= 0.25)
        {
            const double fps = static_cast<double>(fps_frames) / fps_elapsed;
            const double ms  = 1000.0 / (fps > 1e-6 ? fps : 1e-6);
            char title_buf[256];
            std::snprintf(title_buf, sizeof(title_buf), "%s | %.1f FPS (%.2f ms) | LMB Orbit RMB/Wheel Zoom R Reset P Save",
                          state.base_title.c_str(), fps, ms);
            SetWindowTextA(hwnd, title_buf);
            fps_frames = 0;
            fps_time   = now;
        }
    }
}

#else

#include <stdexcept>

void run_realtime_viewer(const ViewerInit &, const RenderRgbCallback &)
{
    throw std::runtime_error("Win32 realtime viewer is only available on Windows; use mode='ppm' on non-Windows hosts.");
}

#endif
