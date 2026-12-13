"""Build an executed notebook with v2 methodology and shared evaluation outputs."""
from pathlib import Path
import nbformat as nb
from nbclient import NotebookClient
root=Path(__file__).resolve().parent
doc=nb.v4.new_notebook()
md,code=nb.v4.new_markdown_cell,nb.v4.new_code_cell
doc.cells=[
md('# Member 5 · NYC Yellow Taxi XGBoost v2\n\n每行代表一个区域在一个小时的需求。预测该小时的 log(1 + pickups)，使用已观测的历史需求、上一小时天气和近期完成行程。'),
code("""from pathlib import Path
import json
import pandas as pd
from IPython.display import display, Image
import shared_features as sf
out=Path('results')
selected=json.loads((out/'selection.json').read_text())
print('训练 / 测试行数',selected['train_rows'],selected['test_rows'])
print('24 个共享特征',sf.TREE_FEATURES)"""),
md('## 特征与异常处理\n\n三个 profile 分别概括本区同星期同小时最近四次、全部历史，以及同小时最近七次的平均 log 需求。短期 lag 捕捉即时变化，24/168 步 lag 和 rolling 描述日周周期。邻区、下客、时长和滞后天气补充本区历史。树可以自行学习小时与周末的交互。zone_tier 与 Borough 用于分组评估。\n\n采用共享 v2 面板提供的 profile 和 lag。训练剔除 2023-09-21 13:00 至 09-24 23:00 以及缺 lag_168 的行。共享历史特征维持交接包定义，故之后的 lag 仍可能含受异常影响的观测。每折 MASE 分母使用 sf.mase_scale 对完整训练时段计算。'),
md('## 五折调参与 Boosting 分析\n\n2023 年 7–11 月逐月验证。树深 7、学习率 0.12 固定，比较 40、80、160 棵树。新树逐轮修正已有模型的 log 需求预测。按排除异常时段的五折平均 RMSE 选轮数，再用同一组折外预测选择使平均 MAE 最小的归零门槛。'),
code("""cv=pd.read_csv(out/'cv.csv')
display(cv.groupby(['subset','rounds'])[['MAE','RMSE','MASE']].mean())
display(cv[cv['rounds']==selected['rounds']])
print('最终轮数',selected['rounds'],'校准门槛',selected['c'])
display(pd.read_csv(out/'importance.csv').head(10))"""),
md('## 2024 年独立测试与 Q4\n\n基础版和校准版均将负预测截为零。校准版再将低于门槛的 log 预测置零。繁忙定义 A 使用全市小时单量的 2023 年第 95 百分位，B 使用本区第 99 百分位及至少 10 单，C 使用实际 log 需求超过历史 profile 至少 log(2) 且至少 10 单。显著性表中的正差值表示 XGBoost 的日均 MAE 低于相应 LR 参照（基础版或校准版的配对比较）。'),
code("""for name in ['overall','significance','significance_calibrated_pair','busy_mae','busy_bias','by_borough','by_demand_level']:
    print(name)
    display(pd.read_csv(out/'q4'/f'{name}.csv',index_col=0).round(4))
display(Image(filename=str(out/'q4/by_hour.png')))"""),
md('## 复现\n\n在本目录运行项目虚拟环境中的 Python 执行 train_v2.py，执行 boosting_analysis.py、verify_v2.py 和 feature_experiment.py，最后执行 build_report.py。训练脚本直接导入交接包的两个共享模块。predictions_2024_xgboost.parquet 可通过 hour 和 LocationID 与全组预测逐行连接。')]
doc.cells.insert(-1,md('## 计算成本与参数敏感性\n\n固定 11 月验证集。历史跨度实验逐步加入更早的训练行，记录耗时和进程 RSS 峰值。其余实验一次改动一个参数，与 history_fraction=1 对照。'))
doc.cells.insert(-1,code("display(pd.read_csv(out/'boosting_analysis.csv').round(4))"))
doc.cells.insert(-1,md('## 汇报结论\n\n基础 XGBoost 的测试 MAE 为 0.2422，低于 LR v6 的 0.2502。校准把 XGBoost 的 MAE 降到 0.2161，但 RMSE 从 0.3610 升至 0.3911。全市繁忙时段 A 的 MAE 也随校准下降，而区域极端和突发时段 B、C 的 MAE 略升。强调平均绝对误差时可汇报校准版，关注大误差时应同时呈现基础版。'))
doc.cells.insert(3, md('## 共享特征的筛选依据\n\nRiley 在 2023 年五折扩展窗口上逐组移除线性模型特征，并以验证误差作为筛选依据。移除 profile 后，平均 Log MAE 从 0.21717 升到 0.22394，增加 0.00678，在各组中增幅最大。这个数值来自线性模型消融；XGBoost 沿用此共享特征方案，其自身的重要性另按分裂收益报告。\n\n树模型保留区域、小时、星期、周末和节假日，三个历史 profile，1/2/3/24/168 步 lag，3/24/168 步滚动均值，邻区需求，最近下车量与行程时长，以及滞后气温、降雨和合并为七组的天气类别。树可在 hour_of_day 与 is_weekend 上连续分裂来学习交互。\n\n移除 month 的依据是每折验证月份在该折训练期均未出现。移除 trend 后验证 MAE 略降约 0.00014。每个 zone 决定其 borough，因此共享模型保留 zone，并用 Borough 汇总分区误差。2024 测试集仅用于最终评价。'))
doc.cells.insert(-1, md("## XGBoost 特征增减实验\n\n固定 160 棵树、既有参数、随机种子与训练行，比较未校准的 log 预测。仅使用 2023 年数据。下表为剔除异常时段的五折等权均值。delta 是实验值减去共享 24 列对照值，负数表示改善。三个 profile 和三个天气变量分别整组移除。新增的趋势为短期、日、周趋势，网约车变量为同区 HVFHV 的 1、24、168 步滞后需求。"))
doc.cells.insert(-1, code("""exp = out/'feature_experiment'
display(pd.read_csv(exp/'comparison.csv', index_col=0).round(6))
fold = pd.read_csv(exp/'folds.csv').query("subset=='without_outage'")
rmse = fold.pivot(index='month', columns='variant', values='RMSE')
display(rmse.sub(rmse.shared24, axis=0).round(6))"""))
doc.metadata.kernelspec={'name':'python3','language':'python','display_name':'Python 3'}
NotebookClient(doc,timeout=120,resources={'metadata':{'path':str(root)}}).execute()
nb.write(doc,root/'Member5_XGBoost_v2.ipynb')
