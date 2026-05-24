# GA-TSP 并行编程实验

基于遗传算法（GA）求解旅行商问题（TSP）的单机并行编程实验，实现了主从模型（Master-Slave）和岛屿模型（Island Model）两种并行架构，支持 Pthreads 和 OpenMP 两种线程库，以及 AVX2 SIMD 优化。

## 文件说明

| 文件 | 说明 |
|------|------|
| `common.h` | 头文件：数据结构定义、函数声明、全局参数配置 |
| `ga_ops.c` | 遗传算法核心操作库（所有版本共用）：LCG随机数、OX交叉、交换变异、锦标赛选择、适应度评估（标量/AVX2） |
| `serial.c` | 串行基准版本 |
| `ms_pthread.c` | 主从模型 - Pthreads实现（优化版：遗传操作+评估均并行） |
| `ms_omp.c` | 主从模型 - OpenMP实现（优化版） |
| `ms_pthread_classic.c` | 主从模型 - Pthreads标准版（仅评估并行，遗传操作串行，用于Amdahl分析） |
| `island_pthread.c` | 岛屿模型 - Pthreads实现 |
| `island_omp.c` | 岛屿模型 - OpenMP实现 |
| `dataset_gen.c` | TSP数据集生成器（随机生成城市坐标和距离矩阵） |
| `Makefile` | 编译脚本 |

## 关键参数

| 参数 | 值 | 说明 |
|------|-----|------|
| `POP_SIZE_TOTAL` | 4096 | 强扩展性：固定总种群规模 |
| `POP_PER_ISLAND` | 512 | 岛屿模型每岛基数 |
| `GENERATIONS` | 1000 | 默认迭代代数 |
| `PC` | 0.9 | 交叉概率（OX顺序交叉） |
| `PM` | 0.2 | 变异概率（交换变异） |
| `MIG_FREQ` | 50 | 迁移频率（岛屿模型每50代迁移一次） |
| `MIG_SIZE` | 4 | 每次迁移交换的最优个体数 |

## 依赖环境

- GCC 10+ with OpenMP and Pthreads support
- x86-64 CPU with AVX2 support（用于SIMD版本）
- Windows (MinGW-w64) or Linux

## 编译

```bash
make all
```

编译生成以下可执行文件：

| 可执行文件 | 说明 |
|-----------|------|
| `serial` | 串行基准 |
| `ms_pthread` | 主从模型 - Pthreads标量 |
| `ms_omp` | 主从模型 - OpenMP标量 |
| `ms_pthread_simd` | 主从模型 - Pthreads + AVX2 |
| `ms_omp_simd` | 主从模型 - OpenMP + AVX2 |
| `island_pthread` | 岛屿模型 - Pthreads标量 |
| `island_omp` | 岛屿模型 - OpenMP标量 |
| `island_pthread_simd` | 岛屿模型 - Pthreads + AVX2 |
| `island_omp_simd` | 岛屿模型 - OpenMP + AVX2 |
| `ms_pthread_classic` | 标准主从模型（串行遗传操作，用于Amdahl分析） |

## 运行

### 1. 生成数据集

```bash
./dataset_gen <N> <seed>
# 例如：生成100个城市的随机数据集
./dataset_gen 100 42
```

生成 `tsp_100.txt`（包含城市坐标和距离矩阵）。

### 2. 运行单个测试

```bash
./serial <datafile> <generations>
./ms_pthread <datafile> <threads> <generations>
./ms_omp <datafile> <threads> <generations>
./island_pthread <datafile> <threads> <generations>
./island_omp <datafile> <threads> <generations>
```

示例：
```bash
./serial tsp_500.txt 1000
./ms_pthread tsp_500.txt 8 1000
./island_omp tsp_500.txt 16 1000
```

### 3. 完整测试矩阵

使用 `tools/run_all.py` 一键运行全部测试（需提前生成 N=48/100/200/500/1000/2000 的数据集）：

```bash
cd ..
python tools/run_all.py
```

测试矩阵覆盖：
- 问题规模 N = 48, 100, 200, 500, 1000, 2000
- 线程数 T = 1, 2, 4, 8, 16
- 9个版本（Serial + 4标量 + 4SIMD）

结果保存至 `results/results.csv`。

## 实验结果可视化

```bash
python tools/plot_results.py
```

生成加速比曲线、可扩展性柱状图和SIMD对比图。

## 测试矩阵概览

| 规模 N | 城市数范围 | 距离矩阵大小 |
|--------|-----------|-------------|
| 48 | 小规模 | ~9 KB |
| 100 | 较小规模 | ~40 KB |
| 200 | 中等规模 | ~160 KB |
| 500 | 较大规模 | ~1 MB |
| 1000 | 大规模 | ~4 MB |
| 2000 | 超大规模 | ~16 MB |

## 核心结论

1. **岛屿模型扩展性优于主从模型**：T=16时岛屿模型加速比达11.68x（N=2000），主从模型为7.85x
2. **Amdahl瓶颈突破**：标准主从模型串行比例f=94%，优化版降至5%–10%
3. **SIMD效果有限**：AVX2 gather在随机访问模式下缓存未命中率高，性能不如标量
4. **问题规模与并行效率正相关**：N≥1000时T=16效率可达45%–73%
