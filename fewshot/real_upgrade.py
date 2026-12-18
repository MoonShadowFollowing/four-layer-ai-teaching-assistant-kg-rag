"""Run separately trained CE baseline and CE+alignment under a bounded CPU budget."""
import argparse,json,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def main():
 p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=300);p.add_argument('--episodes',type=int,default=50);a=p.parse_args()
 for name,weight in [('ce_baseline',0),('ce_alignment',.01)]:
  command=[sys.executable,str(ROOT/'experiment.py'),'--data',str(ROOT/'data'),'--steps',str(a.steps),'--episodes',str(a.episodes),'--queries','5','--width','16','--batch','16','--inner-steps','1','--head-steps','20','--stat-batches','10','--align-weight',str(weight),'--out',name]
  print('Starting',name,flush=True);subprocess.run(command,cwd=ROOT,check=True)
 base=json.loads((ROOT/'ce_baseline'/'experiment.json').read_text());aligned=json.loads((ROOT/'ce_alignment'/'experiment.json').read_text())
 rows=[]
 for shot in ('1','5'):
  for name,source,key in [('普通ResNet12线性头',base,'ResNet12_linear'),('普通ResNet12原型',base,'ResNet12_proto'),('MAML',base,'MAML'),('对齐骨干普通原型',aligned,'ResNet12_proto'),('对齐骨干加校准',aligned,'calibration'),('对齐骨干加原型更新',aligned,'prototype_update'),('对齐骨干联合方案',aligned,'calibration_plus_update')]:
   rows.append({'shot':shot,'method':name,**source['results'][shot][key]})
 out={'status':'REAL_MINI_IMAGENET_LIMITED_BUDGET_PRELIMINARY','source_manifest':json.loads((ROOT/'data_manifest.json').read_text()),'steps_each':a.steps,'episodes_each':a.episodes,'rows':rows,'limitations':['Not converged or publication-level reproduction','Single seed and only one MAML inner step','MAML trained 1-shot; 5-shot is cross-shot evaluation','No actual edge-device deployment','Mean shift cancels in Euclidean prototype distances']}
 (ROOT/'真实实验汇总.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
 report=['# mini-ImageNet真实数据初步实验','本次在真实mini-ImageNet类别划分上运行，不是合成特征模拟。受限训练预算的结果仅用于验证工程和初步比较，不能当作充分收敛或论文级精度。',f'每个配置训练{a.steps}步，每种shot评测{a.episodes}个固定episode。普通基线独立采用零对齐权重训练；改进骨干采用交叉熵加0.01对齐正则训练。同一shot下配对使用相同episode，校准参数仅由验证集选择。','|shot|方法|准确率|95%近似区间半宽|','|---|---|---:|---:|']
 for r in rows:report.append(f'|{r["shot"]}|{r["method"]}|{100*r["accuracy"]:.2f}%|{100*r["ci95_normal_approx"]:.2f}个百分点|')
 report+=['当前限制包括单训练种子、窄通道GroupNorm骨干、MAML训练1-shot却跨shot评测5-shot、仅一次内循环更新。应增加训练预算并检查验证曲线，再进行多训练种子统计。本次没有端侧设备延迟与内存结果。','此前PPT明确为合成特征机制演示；这些真实初步结果应作为新增章节，不应删除原模拟标识或将两类数据混成一张真实性能表。']
 (ROOT/'真实数据初步实验.txt').write_text('\n\n'.join(report),encoding='utf-8');print('Saved real experiment summary',flush=True)
if __name__=='__main__':main()
