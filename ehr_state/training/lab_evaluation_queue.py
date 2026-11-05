"""Verify and publish a finite held-out lab evaluation when all GPU shards finish."""
import argparse
import html
import json
import time
from pathlib import Path

from ehr_state.training.verify_lab_evaluation import verify


def alive(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().split(") ", 1)[1][0] != "Z"
    except FileNotFoundError:
        return False


def render(report, targets, previous, cache_summary):
    results = report["results"]
    cap = cache_summary.get("cap_per_task", 10000)
    sampling = "使用全部符合规则的测试记录，不进行抽样" if cap <= 0 else f"每项、每类截止点最多{cap:,}条，按类别比例固定抽样"
    missing = {b: sum(t["auroc"] is None for t in results[b+"_Best"].values())
               for b in ["medication", "observation"]}
    escape = lambda value: html.escape(str(value))
    score = lambda value: "—" if value is None else f"{value:.4f}"
    rows, summaries = [], []
    for branch in ["medication", "observation"]:
        for version in ["Best", "Final"]:
            tasks = list(results[branch+"_"+version].values())
            valid = [x["binary_auroc"] for x in tasks if x["binary_auroc"] is not None]
            summaries.append(f"<tr><td>{'给药' if branch == 'medication' else '观察'}截止点</td><td>{version}</td>"
                f"<td>{sum(t['n'] for t in tasks):,}</td><td>{len(valid)}/154</td>"
                f"<td>{score(sum(valid)/len(valid))}</td></tr>")
    for target in targets:
        suffix = target["key"].replace(":", "_").replace("/", "_")
        scores = [results[branch+"_"+version]["lab_"+branch+"_"+suffix]
                  for branch in ["medication", "observation"] for version in ["Best", "Final"]]
        cells = []
        for branch in range(2):
            cells.append(f"<td>{scores[branch*2]['n']:,}</td>")
            for result in scores[branch*2:branch*2+2]:
                cells.append(f'<td class="auc" data-binary="{score(result["binary_auroc"])}" '
                             f'data-native="{score(result["auroc"])}">{score(result["binary_auroc"])}</td>')
        rows.append("<tr>" + "".join(f"<td>{escape(target.get(k,''))}</td>"
                    for k in ["source", "group", "code", "itemid", "zh", "name"]) + "".join(cells) + "</tr>")
    mapping = dict(ALB="1751-7", ALP="6768-6", CR="2160-0", Glucose="2345-7", HB="718-7",
        INR="6301-6", N_Percent="770-8", PLT="777-3", PT="5902-2", TP="2885-2",
        Uric_Acid="3084-1", WBC="6690-2", Tacrolimus_Conc="11253-2")
    comparisons = []
    renji = previous.get("results", {}).get("renji", {}).get("best", {}).get("results", {})
    for name, code in mapping.items():
        if name not in renji:
            continue
        values = [results[b+"_Best"][f"lab_{b}_hosp_LOINC_{code}"]["binary_auroc"]
                  for b in ["medication", "observation"]] + [renji[name]["auroc"]]
        comparisons.append(f"<tr><td>{escape(name)}</td><td>{code}</td>"+
                           "".join(f"<td>{score(v)}</td>" for v in values)+"</tr>")
    return '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>全部检验任务评测</title>
<style>body{font:15px/1.6 system-ui;margin:32px;color:#18212b;background:#fafbfc}table{border-collapse:collapse;background:white;width:100%;margin:16px 0}th,td{border:1px solid #d8dee5;padding:7px 10px;text-align:left}th{background:#eef1f5;position:sticky;top:0}td.auc{font-variant-numeric:tabular-nums}input,select{padding:8px;margin:10px}.scroll{overflow:auto;max-height:75vh}p{max-width:1100px}</style>
<h1>全部检验任务评测</h1><p>状态：已完成并核验。MIMIC-IV：141项hosp检验＋13项ICU指标。固定患者测试划分；'''+sampling+'''；两版权重使用相同记录。历史上限32,768个事件，全部参数冻结，未使用目标域标签训练或调参。</p>
<p>Best为原临床结局验证集选择的step 1500；Final为step 14025。此次未根据检验测试结果重新选择权重。正常／异常得分为1−P(正常)，合并偏低和偏高，无新增训练头。</p>
<table><thead><tr><th>历史截止点</th><th>权重</th><th>测试标签</th><th>可计算任务</th><th>平均正常／异常AUROC</th></tr></thead><tbody>'''+"".join(summaries)+'''</tbody></table>
<h2>154项完整结果</h2><p>原始标签按训练时的二分类或三分类计算AUROC／macro AUROC。给药分支'''+str(missing["medication"])+'''项、观察分支'''+str(missing["observation"])+'''项原始AUROC不可计算，记为“—”；完整正常／异常结果见表。ICU部分包含监护指标。</p>
<input id="search" placeholder="搜索Code、指标或临床组"><select id="metric"><option value="binary">正常／异常 AUROC</option><option value="native">原始类别 AUROC／macro AUROC</option></select>
<div class="scroll"><table id="tasks"><thead><tr><th>来源</th><th>临床组</th><th>Code</th><th>itemid</th><th>指标</th><th>原始名称</th><th>给药n</th><th>给药Best</th><th>给药Final</th><th>观察n</th><th>观察Best</th><th>观察Final</th></tr></thead><tbody>'''+"".join(rows)+'''</tbody></table></div>
<h2>与Renji对应指标的描述性对照</h2><p>以下均为Best权重的正常／异常AUROC。MIMIC预测截止点之后的下一次检测，Renji使用目标检测日之前的历史预测当天检测（术后一年内）。Renji沿用其原二分类标签文本；MIMIC合并原始类别。因此该表呈现不同队列和协议的结果差异，不能单独归因于标签相似度或某个模型模块。</p>
<table><thead><tr><th>Renji指标</th><th>MIMIC LOINC</th><th>MIMIC给药截止点</th><th>MIMIC观察截止点</th><th>Renji</th></tr></thead><tbody>'''+"".join(comparisons)+'''</tbody></table>
<p>每条预测已与固定测试缓存核对记录ID、标签及严格晚于截止点的目标时间；重新计算全部指标后登记outputs/index.json。验证集缓存已构建，此次表格报告测试集。</p>
<script>document.querySelector('#search').oninput=e=>{const q=e.target.value.toLowerCase();document.querySelectorAll('#tasks tbody tr').forEach(r=>r.hidden=!r.textContent.toLowerCase().includes(q))};document.querySelector('#metric').onchange=e=>document.querySelectorAll('.auc').forEach(c=>c.textContent=c.dataset[e.target.value]);</script></html>'''


def run(root, folder, cache_root=None, model_suffix=""):
    cache_root = Path(cache_root) if cache_root is not None else root / "input/cache/lab_evaluation"
    launch = json.loads((folder / "launch.json").read_text())
    while True:
        waiting = []
        for worker in launch["workers"]:
            completed = folder / (worker["name"] + ".json")
            if completed.exists():
                report = json.loads(completed.read_text())
                if len(report["results"]) != 154:
                    raise ValueError("Incomplete task coverage in inference shard")
            elif not alive(worker["pid"]):
                raise RuntimeError("Evaluation worker failed: " + worker["name"])
            else:
                waiting.append(worker["name"])
        (folder / "status.json").write_text(json.dumps(dict(status="running" if waiting else "verifying", waiting=waiting)))
        if not waiting:
            break
        time.sleep(20)
    report = verify(root, folder, 2, cache_root, model_suffix)
    report["cache_summary"] = json.loads((cache_root / "summary.json").read_text())
    targets = json.loads((folder / "approved_prediction_targets.json").read_text())["targets"]
    previous = json.loads((folder / "previous_classification_results.json").read_text())
    (folder / "全部检验任务评测.html").write_text(render(report, targets, previous, report["cache_summary"]))
    (folder / "verified_results.json").write_text(json.dumps(report, indent=2))
    (folder / "status.json").write_text(json.dumps(dict(status="complete", verified_task_evaluations=616)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--model-suffix", default="")
    args = parser.parse_args()
    try:
        run(args.root, args.output, args.cache_root, args.model_suffix)
    except Exception as error:
        (args.output / "status.json").write_text(json.dumps(dict(status="failed", error=str(error))))
        raise


if __name__ == "__main__":
    main()
