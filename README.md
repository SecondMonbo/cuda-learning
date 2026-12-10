# CUDA Learning

CUDA 学习仓库。

除了早期的单文件示例（`add.cu`、`reduction.cu`、`transpose.cu`、`1024matrix_copy.cu`），这里还有一套按阶段递进的 **3D Gaussian Splatting** 渲染练习，从"一个高斯"一路做到"tile 分块光栅化"。

## 3DGS 阶段

| 目录 | 内容 |
|---|---|
| `01_single_gs` | 单个高斯的完整链路：相机变换、协方差传播（$J\Sigma J^\top$）、屏幕空间光栅化 |
| `02_single_sh3` | 加上三阶球谐（SH），实现视角相关的颜色 |
| `03_multi_input_order` | 多个高斯按输入顺序做 over 合成 |
| `04_global_depth_sort` | 先按相机空间深度全局排序，再按前后顺序混合 |
| `05_tile_binning` | 16×16 tile 分块 + 复合键排序 + 每 tile 候选列表 |

每个阶段都是可独立编译运行的小程序，目录结构一致：

```
<stage>/
  src/         # kernel 与宿主侧代码
  include/     # 数据结构、数学库、练习用的头文件
  scenes/      # 场景配置（JSON）
  config.json  # 渲染配置：高斯参数、相机内外参、输出设置
```

`include/exercises/` 下是需要自己实现的函数骨架，`TODO` 注释写明了每一步的目标；其余部分给出了完整实现，可以直接对照阅读。
