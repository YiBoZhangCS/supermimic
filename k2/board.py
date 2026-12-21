"""Read-only K2 view of the existing team training dashboard."""

import argparse
import hashlib
import importlib.util
import json
import re
from http.server import ThreadingHTTPServer
from pathlib import Path

DASHBOARD = "06c3ba5cb78a9e7d55c1420ed5c394d334048dee10f0b742e40919cd797e0ab4"
PANEL = """
<section class="panel">
<h2>独立物理仿真 · ONNX</h2>
<div class="muted" id="progress"></div>
<div id="demo" style="display:flex;gap:12px;flex-wrap:wrap"></div>
<div style="overflow:auto"><table><thead><tr><th>新增步数</th><th>评估集</th><th>到末帧</th>
<th>平均归一化回报</th><th>双腕 P95 中位数</th><th>足滑中位数</th><th>限幅中位数</th>
</tr></thead><tbody id="scores"></tbody></table></div>
<div class="muted">0 步为旧 230k 策略加相同目标限幅。选模使用固定训练子集。到末帧只代表未触发终止条件。全部结果均为仿真。</div>
</section>
<script>
async function k2refresh(){
 const info=await fetch('/k2').then(r=>r.json());
 const remaining=Math.max(0,Math.ceil((info.deadline-Date.now()/1000)/60));
 document.getElementById('progress').textContent=info.status+' · GPU 5 · '+(remaining ? '预算窗口剩余 '+remaining+' 分钟':'本轮预算窗口已结束')+' · 训练步数从迁移后重新计数';
 const rows=info.reports.map(r=>{
   const tr=document.createElement('tr');
   for (const val of [r.step, r.split==='test'?'留出':'选模', r.finished+'/'+r.total,
    r.mean_return.toFixed(4), (r.wrist*100).toFixed(2)+' cm',(r.slip*100).toFixed(2)+' cm/s',(r.saturation*100).toFixed(2)+'%']){
    const td=document.createElement('td');td.textContent=val;tr.append(td);
   }return tr;
 });
 document.getElementById('scores').replaceChildren(...rows);
 const box=document.getElementById('demo');
 for (const [name,label] of Object.entries(info.videos)){
   if(document.getElementById('v-'+name))continue;
   const div=document.createElement('div');div.style='flex:1 1 320px;max-width:680px;margin:12px 0';
   div.textContent=label;
   const v=document.createElement('video');v.controls=true;v.muted=true;v.id='v-'+name;v.preload='metadata';
   v.style='width:100%;display:block;margin-top:6px';v.src='/video/'+name+'.mp4';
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
  "down_fail": "06 高难动作与失败分析",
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
      'target_bound_fraction:["目标触边占比 (%)",100], reserved_gib:["Torch 保留显存 (GiB)"], env_steps_s:["环境步 / 秒"]',
    )
    .replace('<section class="cols">', PANEL + '<section class="cols">', 1)
  )
  logs = run.parents[1] / "logs"
  deadline = int((logs / (run.name + ".deadline")).read_text())

  class Handler(board.make_handler(run, run)):
    def do_GET(self):
      if self.path == "/k2":
        reports = [
          json.loads(s.read_text()) for s in (run / "evals").glob("*/*/summary.json")
        ]
        videos = {
          k: v for k, v in MOVIES.items() if (run / "demo" / (k + ".mp4")).is_file()
        }
        final = logs / (run.name + ".final")
        status = (
          "训练进程已退出，退出码 " + final.read_text().strip()
          if final.exists()
          else "等待训练进程退出记录"
        )
        self._send(
          json.dumps(
            dict(
              deadline=deadline,
              status=status,
              reports=sorted(
                reports, key=lambda x: (x["split"], x["step"]), reverse=True
              ),
              videos=videos,
            )
          ),
          "application/json",
        )
        return
      match = re.fullmatch(r"/video/([a-z_]+)\.mp4", self.path)
      if match and match[1] in MOVIES:
        path = run / "demo" / (match[1] + ".mp4")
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
