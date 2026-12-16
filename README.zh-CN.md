# 变负荷下考虑预算约束的汽轮机与再热器分组维修

[English](README.md) · [引用论文](#论文引用) · [仿真数据](simulation/README.md) · [算法与复算范围](research/README.md)

本仓库配套英文匿名手稿 *Budget-aware grouping of turbine and reheater maintenance under variable load*。当再热器清洗可以在汽轮机低压缸停机期间完成时，是否合修还取决于这笔支出会不会挤占后续维修预算。

研究从同一维修机会出发，分别计算同时清洗两部件、仅清洗低压缸并暂扣等额资金、仅清洗低压缸并保留余款三种情况下的后续费用。前两种方案的对比给出即时清洗收益，后两种方案的对比给出保留资金的价值。

## 快速复算

推荐使用 Python 3.13。在仓库根目录运行以下命令。

```sh
python -m pip install -r requirements.txt
python -B verify.py --quick
```

运行 `python -B verify.py` 可核对逐期费用、重放维修决策，并检查热力响应和短期排程。添加 `--workers 4` 可重复全部 9,565 次随机搜索。

## 纯仿真结果

以下结果取自 720 个独立验证起点。每个起点在各策略之间配对，均纳入统计。

| 策略 | 平均周期费用 | 平均停机时间（h） |
| --- | ---: | ---: |
| 原滚动策略 | 71.57 | 315.8 |
| 按再热器损失和剩余时间合修 | 67.51 | 287.7 |
| 仅按再热器损失合修 | 66.67 | 283.7 |

相对原策略，组合规则平均节省 4.06 个费用单位，配对 95% 区间为 [2.96, 5.30]。153 个起点费用降低，476 个不变，91 个增加。额外加入时间条件的收益随负荷序列而变化。

另用 240 个起点比较不同维修策略。五个合成样例支持 15 条完整路径重放。运行 `python -B simulation/run.py --replay-only` 可查看其中的资金取舍。

## 保密和可复现范围

论文的主分析同时使用合成负荷与现场记录衍生负荷。本仓库仅提供纯仿真数据和算法，不含企业名称、位置、原始记录、压力排名、逐期现场负荷、具体停机窗口或这些负荷下的运行轨迹。仓库中的统计量对应纯仿真子集。论文中两类负荷的合并结果无法仅用本仓库复算。

完整生成新轨迹还需要本地仿真软件、物性库和模型资产。[上游训练代码](upstream/README.md) 和 [算法说明](research/README.md) 列出了适用范围。

## 许可与数据署名

| 材料 | 许可 |
| --- | --- |
| 源代码及配套软件说明 | [MIT](LICENSE) |
| 纯仿真数据，包括归档输入、仿真轨迹和评价结果 | [CC BY 4.0](LICENSE-DATA.txt) |

数据许可覆盖 `simulation/data/` 下的全部文件和 `research/` 内的纯仿真数据，包括 CSV 文件、压缩记录、测试算例、示例数组和以 JSON 保存的仿真结果。代码许可覆盖算法实现、运行配置和随代码提供的拟合参数。第三方软件、商业物性库和企业保密数据均不在本次授权范围内。

**数据署名示例**　Budget-Aware-Group-Maintenance contributors (2026). *Synthetic data for Budget-aware grouping of turbine and reheater maintenance under variable load*. [数据来源](https://github.com/aiuccCN/Budget-Aware-Group-Maintenance) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。如对数据做过修改，请注明改动。

## 论文引用

当前为匿名未发表手稿。采用本文方法、代码或合成数据时，请优先引用配套论文。

> Anonymous (2026). *Budget-aware grouping of turbine and reheater maintenance under variable load*. Unpublished manuscript.

[BibTeX](CITATION.bib) · [GitHub 引用文件](CITATION.cff)
