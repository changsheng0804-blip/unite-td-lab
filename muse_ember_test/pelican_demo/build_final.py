"""Assemble final animation from stage2_bird.svg per LEDGER.md coordinates.
Run: python3 muse_ember_test/pelican_demo/build_final.py
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = (HERE / "stage2_bird.svg").read_text()

STYLE = """<style>
  #rider { animation: ride 30s linear forwards; }
  @keyframes ride {
    0% { transform: translate(90px,512px); }
    18% { transform: translate(295px,512px); }
    38% { transform: translate(295px,512px); }
    52% { transform: translate(560px,506px); }
    68% { transform: translate(740px,512px); }
    100% { transform: translate(740px,512px); }
  }
  .wheelSpin { transform-box: fill-box; transform-origin: center; animation: spin 30s linear forwards; }
  @keyframes spin {
    0% { transform: rotate(0deg); } 18% { transform: rotate(244deg); }
    38% { transform: rotate(244deg); } 52% { transform: rotate(560deg); }
    68% { transform: rotate(775deg); } 100% { transform: rotate(775deg); }
  }
  .lampR { animation: lampR 30s linear forwards; }
  @keyframes lampR { 0%,16% {opacity:.15} 18%,36% {opacity:1} 39%,100% {opacity:.15} }
  .lampY { animation: lampY 30s linear forwards; }
  @keyframes lampY { 0%,16% {opacity:.15} 18%,36% {opacity:.15} 37% {opacity:1} 39%,100% {opacity:.15} }
  .lampG { animation: lampG 30s linear forwards; }
  @keyframes lampG { 0%,16% {opacity:1} 18%,36% {opacity:.15} 38%,100% {opacity:1} }
  #doorPanel { transform-box: fill-box; transform-origin: left center; animation: doorOpen 30s linear forwards; }
  @keyframes doorOpen { 0%,78% {transform: scaleX(1)} 88%,100% {transform: scaleX(0.15)} }
  #boxInPouch { animation: boxOut 30s linear forwards; }
  @keyframes boxOut { 0%,80% {opacity:1} 84%,100% {opacity:0} }
  #boxFly { animation: boxFly 30s linear forwards; }
  @keyframes boxFly {
    0%,80% { opacity:0; transform: translate(0px,0px); }
    82% { opacity:1; transform: translate(0px,0px); }
    92%,100% { opacity:1; transform: translate(105px,137px); }
  }
  .cap1 { animation: cap1 30s linear forwards; }
  @keyframes cap1 { 0%,16% {opacity:1} 20%,100% {opacity:0} }
  .cap2 { animation: cap2 30s linear forwards; }
  @keyframes cap2 { 0%,16% {opacity:0} 20%,66% {opacity:1} 70%,100% {opacity:0} }
  .cap3 { animation: cap3 30s linear forwards; }
  @keyframes cap3 { 0%,70% {opacity:0} 76%,100% {opacity:1} }
</style>
"""

SCENE = """  <!-- departure house (left) -->
  <g>
    <rect x="30" y="330" width="240" height="230" fill="#ffe9c4" stroke="#d9a05b" stroke-width="3"/>
    <polygon points="10,330 150,265 290,330" fill="#b5522f"/>
    <rect x="120" y="420" width="62" height="140" fill="#8a5a33"/>
    <rect x="52" y="370" width="52" height="52" fill="#ffd76e" stroke="#8a5a33" stroke-width="4"/>
    <rect x="205" y="370" width="52" height="52" fill="#ffd76e" stroke="#8a5a33" stroke-width="4"/>
  </g>
  <!-- destination house (right) -->
  <g>
    <rect x="1010" y="330" width="270" height="230" fill="#ffe3c4" stroke="#d9a05b" stroke-width="3"/>
    <polygon points="990,330 1145,258 1300,330" fill="#b5522f"/>
    <rect x="1030" y="375" width="46" height="46" fill="#ffd76e" stroke="#8a5a33" stroke-width="4"/>
  </g>
  <!-- tree + fence -->
  <g>
    <rect x="470" y="470" width="14" height="90" fill="#8a5a33"/>
    <circle cx="477" cy="430" r="42" fill="#57a65a"/><circle cx="445" cy="460" r="30" fill="#6fbf73"/><circle cx="510" cy="460" r="30" fill="#3e8f4f"/>
    <g stroke="#ffffff" stroke-width="7" opacity="0.9">
      <path d="M330 520 H470 M330 545 H470"/>
      <path d="M345 505 V560 M385 505 V560 M425 505 V560"/>
    </g>
  </g>
  <!-- traffic light at x=648 -->
  <g>
    <rect x="644" y="300" width="9" height="260" fill="#374151"/>
    <rect x="616" y="168" width="54" height="140" rx="12" fill="#1f2937"/>
    <circle cx="643" cy="200" r="17" fill="#7f1d1d"/>
    <circle cx="643" cy="200" r="17" fill="#ef4444" class="lampR"/>
    <circle cx="643" cy="238" r="17" fill="#713f12"/>
    <circle cx="643" cy="238" r="17" fill="#facc15" class="lampY"/>
    <circle cx="643" cy="276" r="17" fill="#14532d"/>
    <circle cx="643" cy="276" r="17" fill="#22c55e" class="lampG"/>
  </g>
  <!-- puddle on near lane -->
  <ellipse cx="840" cy="606" rx="85" ry="15" fill="#7dd3fc" opacity="0.85"/>
  <ellipse cx="815" cy="602" rx="34" ry="6" fill="#bae6fd" opacity="0.9"/>
  <!-- customer behind door -->
  <g>
    <circle cx="1125" cy="398" r="21" fill="#ffd9b3" stroke="#b07a45" stroke-width="2"/>
    <path d="M1105 392 Q1125 372 1145 392" fill="none" stroke="#6b4a2a" stroke-width="5"/>
    <circle cx="1118" cy="398" r="2.5" fill="#222"/><circle cx="1133" cy="398" r="2.5" fill="#222"/>
    <path d="M1118 410 Q1125 416 1133 410" fill="none" stroke="#222" stroke-width="2"/>
    <rect x="1106" y="420" width="40" height="92" rx="8" fill="#2e7d6b"/>
    <path d="M1112 448 L1098 472" stroke="#ffd9b3" stroke-width="10" stroke-linecap="round"/>
    <circle cx="1096" cy="476" r="10" fill="#ffd9b3" stroke="#b07a45" stroke-width="2"/>
  </g>
  <g id="doorPanel">
    <rect x="1092" y="355" width="72" height="205" fill="#8a5a33" stroke="#6b4423" stroke-width="3"/>
    <circle cx="1152" cy="465" r="6" fill="#facc15"/>
  </g>
"""

CAPTIONS = """  <g class="cap1"><rect x="28" y="648" width="170" height="44" rx="22" fill="#111827" opacity="0.85"/><text x="113" y="677" font-size="20" fill="#fff" text-anchor="middle" font-family="sans-serif">清晨出发</text></g>
  <g class="cap2"><rect x="28" y="648" width="240" height="44" rx="22" fill="#111827" opacity="0.85"/><text x="148" y="677" font-size="20" fill="#fff" text-anchor="middle" font-family="sans-serif">红灯停下 · 等待变绿</text></g>
  <g class="cap3"><rect x="28" y="648" width="200" height="44" rx="22" fill="#111827" opacity="0.85"/><text x="128" y="677" font-size="20" fill="#fff" text-anchor="middle" font-family="sans-serif">送达完成</text></g>
  <g id="boxFly">
    <rect x="962" y="312" width="56" height="42" rx="6" fill="#e2574c" stroke="#b91c1c" stroke-width="2"/>
    <rect x="962" y="312" width="56" height="13" fill="#f87171"/>
    <text x="990" y="341" font-size="13" fill="#7f1d1d" text-anchor="middle" font-family="sans-serif">外卖</text>
  </g>
"""

s = src
# 1) insert style after <svg ...> opening tag line
nl = s.index("\n")
s = s[:nl+1] + STYLE + s[nl+1:]
# 2) insert scene before rider group
marker = '<g transform="translate(90,512)">'
assert marker in s
s = s.replace(marker, SCENE + '  <g id="rider">')
# 3) wheels: wrap uses in spin groups
s = s.replace('<use href="#wheel" x="0" y="0"/>', '<g class="wheelSpin"><use href="#wheel"/></g>')
s = s.replace('<g transform="translate(170,0)"><use href="#wheel"/></g>',
              '<g transform="translate(170,0)"><g class="wheelSpin"><use href="#wheel"/></g></g>')
# 4) box in pouch gets id for fade-out
s = s.replace('<g transform="rotate(6 250 -179)">', '<g id="boxInPouch" transform="rotate(6 250 -179)">')
# 5) captions + flying box before </svg>
s = s.replace("</svg>", CAPTIONS + "</svg>")
(HERE / "pelican_tool.svg").write_text(s)
print("built pelican_tool.svg")
