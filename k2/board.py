"""Read-only K2 view of the existing team training dashboard."""

import argparse
import hashlib
import importlib.util
import json
import re
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

DASHBOARD = "06c3ba5cb78a9e7d55c1420ed5c394d334048dee10f0b742e40919cd797e0ab4"
PANEL = """
<section class="panel">
<h2>独立物理仿真 · ONNX</h2>
<div class="muted" id="progress"></div>
<div id="demo" style="display:flex;gap:12px;flex-wrap:wrap"></div>
<div style="overflow:auto"><table><thead><tr><th>新增步数</th><th>评估集</th><th>到末帧</th>
<th>延迟 20 ms 到末帧</th><th>52 轴平台</th><th>演示俯仰误差</th><th>平均归一化回报</th><th>双腕 P95 中位数</th><th>足滑中位数</th><th>限幅中位数</th>
</tr></thead><tbody id="scores"></tbody></table></div>
<div class="muted">52 轴平台列为选模诊断，俯仰误差取站立、抬臂、迈步三段的 RMSE 中位数。0 步为旧 230k 策略加相同目标限幅。选模使用固定训练子集。到末帧只代表未触发终止条件。全部结果均为仿真。</div>
</section>
<script>
async function k2refresh(){
 const info=await fetch('/k2').then(r=>r.json());
 const remaining=Math.max(0,Math.ceil((info.deadline-Date.now()/1000)/60));
 document.getElementById('progress').textContent=info.status+' · GPU 5 · '+(remaining ? '预算窗口剩余 '+remaining+' 分钟':'本轮预算窗口已结束')+' · 训练步数从迁移后重新计数';
 const rows=info.reports.map(r=>{
   const tr=document.createElement('tr');
   for (const val of [r.step, r.split==='test'?'留出':'选模', r.finished+'/'+r.total, r.delayed ? r.delayed.finished+'/'+r.delayed.total : "—",
    r.platform ? r.platform.finished+'/13' : '—', r.platform ? r.platform.pitch.toFixed(1)+'°' : '—',
    r.mean_return.toFixed(4), (r.wrist*100).toFixed(2)+' cm',(r.slip*100).toFixed(2)+' cm/s',(r.saturation*100).toFixed(2)+'%']){
    const td=document.createElement('td');td.textContent=val;tr.append(td);
   }return tr;
 });
 document.getElementById('scores').replaceChildren(...rows);
 const box=document.getElementById('demo');
 if (box.dataset.release!==info.release) {box.replaceChildren();box.dataset.release=info.release;}
 for (const [name,label] of Object.entries(info.videos)){
   if(document.getElementById('v-'+name))continue;
   const div=document.createElement('div');div.style='flex:1 1 320px;max-width:680px;margin:12px 0';
   div.textContent=label;
   const v=document.createElement('video');v.controls=true;v.muted=true;v.id='v-'+name;v.preload='metadata';
   v.style='width:100%;display:block;margin-top:6px';v.src='/video/'+info.release+'/'+name+'.mp4';
   div.append(v);box.append(div);
 }
}
k2refresh();setInterval(k2refresh,30000);
</script>
"""
MOVIES = {
  "hold": "01 站立保持",
  "arm_probe": "02 双肩前抬与回收",
  "standwalk": "03 站立到迈步",
  "reach": "04 伸手",
  "walk": "05 行走",
  "down_fail": "06 向下探取",
}


def main():
  p = argparse.ArgumentParser()
  p.add_argument("dashboard", type=Path)
  p.add_argument("run", type=Path)
  p.add_argument("--port", type=int, default=17871)
  args = p.parse_args()
  run = args.run.resolve(strict=True)
  if hashlib.sha256(args.dashboard.read_bytes()).hexdigest() != DASHBOARD:
    raise ValueError("dashboard version")
  spec = importlib.util.spec_from_file_location("dashboard", args.dashboard)
  board = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(board)
  board.HTML = (
    board.HTML.replace("PSI0 训练看板 · SuperSonic", "K2 全身跟踪 · SuperMimic")
    .replace("PSI0 训练看板", "K2 全身跟踪 · SuperMimic")
    .replace(
      'env_steps_s:["环境步 / 秒"]',
      'pitch_aux_loss:["头部俯仰辅助损失"], target_bound_fraction:["目标触边占比 (%)",100], reserved_gib:["Torch 保留显存 (GiB)"], env_steps_s:["环境步 / 秒"]',
    )
    .replace('<section class="cols">', PANEL + '<section class="cols">', 1)
  )
  simple = (
    json.loads((run / "config.json").read_text()).get("profile") == "simple-bones-v1"
  )
  movies = MOVIES
  if simple:
    movies = {
      "hold": "01 站立保持",
      "arm_probe": "02 单臂微抬",
      "reach": "03 双臂抬起",
      "turn": "04 配合转腰",
    }
    board.HTML = (
      board.HTML.replace("GPU 5", "GPU 6")
      .replace("K2 全身跟踪 · SuperMimic", "SuperMimic · K2 SIMPLE 全身训练")
      .replace("站立、抬臂、迈步三段", "四段站姿动作")
      .replace(
        "0 步为旧 230k 策略加相同目标限幅。",
        "0 步为上轮 4396 策略在同一 SIMPLE 物理环境中的基线。",
      )
      .replace("finished+'/13'", "finished+'/14'")
      .replace("lr:[", "wm_lr:['世界模型学习率'], lr:[")
      .replace("独立物理仿真 · ONNX", "独立物理仿真 · ONNX  ·  22 轴 PD + 8 轴位置")
    )
  logs = run.parents[1] / "logs"
  deadline = int((logs / (run.name + ".deadline")).read_text())

  def movie_path(release):
    return run / (
      "demo" if release == "final" else "video-5000" if simple else "video-500"
    )

  class Handler(board.make_handler(run, run)):
    def do_GET(self):
      if self.path == "/k2":
        reports = [
          json.loads(s.read_text())
          for s in (run / "evals").glob("*/[0-9]*/summary.json")
        ]
        for record in reports:
          path = run / "platform52" / ("%06d" % record["step"]) / "report.json"
          if path.is_file():
            trials = json.loads(path.read_text())["rows"]
            pitch = sorted(
              t["pitch_rmse_deg"]
              for t in trials
              if t["name"] in (movies if simple else ("hold", "arm_probe", "standwalk"))
              and "pitch_rmse_deg" in t
            )
            if len(pitch) == (4 if simple else 3):
              record["platform"] = dict(
                finished=sum(t["reason"] == "motion_end" for t in trials),
                pitch=sum(pitch[1:3]) / 2 if simple else pitch[1],
              )
        release = "final" if (run / "demo").is_dir() else "preview"
        videos = {
          k: (
            f"{5000 if simple else 500} 步预览 · "
            if release == "preview"
            else "选定策略 · "
          )
          + v
          for k, v in movies.items()
          if (movie_path(release) / (k + ".mp4")).is_file()
        }
        final = logs / (run.name + ".final")
        status = (
          "训练进程已退出，退出码 " + final.read_text().strip()
          if final.exists()
          else "近期有训练更新"
          if time.time() - (run / "metrics.jsonl").stat().st_mtime < 180
          else "超过 3 分钟无新指标，请检查日志"
        )
        selection = run / "selection.json"
        if selection.is_file():
          best = json.loads(selection.read_text())["best"]
          status += f" · 选中第 {best['step']} 步"
        self._send(
          json.dumps(
            dict(
              deadline=deadline,
              status=status,
              reports=sorted(
                reports, key=lambda x: (x["split"], x["step"]), reverse=True
              ),
              videos=videos,
              release=release,
            )
          ),
          "application/json",
        )
        return
      match = re.fullmatch(r"/video/(preview|final)/([a-z_]+)\.mp4", self.path)
      if match and match[2] in movies:
        path = movie_path(match[1]) / (match[2] + ".mp4")
        if not path.is_file() or path.is_symlink():
          return self.send_error(404)
        size = path.stat().st_size
        segment = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
        start = int(segment[1]) if segment else 0
        end = min(size - 1, int(segment[2])) if segment and segment[2] else size - 1
        if not 0 <= start <= end:
          return self.send_error(416)
        self.send_response(206 if segment else 200)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        if segment:
          self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        with path.open("rb") as stream:
          stream.seek(start)
          self.wfile.write(stream.read(end - start + 1))
        return
      super().do_GET()

  ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
  main()
