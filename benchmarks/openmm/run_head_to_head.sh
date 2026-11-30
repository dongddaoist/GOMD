#!/bin/bash
# Head-to-head on the RTX 5070 laptop: OpenMM 8.6.1 vs GOMD, same GPU, runs alternated
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
OPY=/home/dd_linux/micromamba/envs/openmm/bin/python
GPY=/home/dd_linux/micromamba/envs/gomd/bin/python
B=/home/dd_linux/omm_bench; G=/home/dd_linux/gomd_run; O=$G/md-output
echo "== OpenMM standard benchmarks $(date +%H:%M)"
cd $B/src && $OPY benchmark.py --platform=CUDA --test=pme,apoa1pme,amoebapme --precision=single,mixed --seconds=30 --style=table 2>&1 | grep -E "^(pme|apoa1pme|amoebapme|Test|gpu|openmm)"
gomd_ms() { grep 'ms/step avg' "$1" | sed 's/.*MD, \([0-9.]*\) ms.*/\1/'; }
cd $G
for i in 1 2; do
  echo "== md-input round $i $(date +%H:%M)"
  $GPY -m gomd.main_scan --input-dir $O/n2_cls_strong_restart --ref-dir ./pkg --restart-dir none --ensemble nvt --steps 4000 --print-every 1000 --out $O/bm_g_cls_$i.out > /dev/null 2>&1
  echo "RESULT GOMD cls NVT explicit-k dt 0.5: $(gomd_ms $O/bm_g_cls_$i.out) ms/step"
  $GPY -m gomd.main_scan --input-dir $O/n2_cls_strong_restart --ref-dir ./pkg --restart-dir none --ensemble nvt --kspace pme --steps 4000 --print-every 1000 --out $O/bm_g_clsp_$i.out > /dev/null 2>&1
  echo "RESULT GOMD cls NVT PME dt 0.5: $(gomd_ms $O/bm_g_clsp_$i.out) ms/step"
  for p in mixed single; do $OPY $B/omm_port.py $B/data/mdinput_cls.npz time cls --precision $p --steps 4000 2>&1 | grep -E "RESULT|Error|error"; done
  $GPY -m gomd.main_scan --input-dir $O/n2_pol_restart --ref-dir ./pkg --restart-dir none --polarizable --tolpol 1e-8 --ensemble nvt --steps 2000 --print-every 500 --out $O/bm_g_pol_$i.out > /dev/null 2>&1
  echo "RESULT GOMD pol NVT explicit-k tolpol 1e-8 dt 0.5: $(gomd_ms $O/bm_g_pol_$i.out) ms/step"
  $GPY -m gomd.main_scan --input-dir $O/n2_pol_restart --ref-dir ./pkg --restart-dir none --polarizable --tolpol 1e-8 --ensemble nvt --kspace pme --steps 2000 --print-every 500 --out $O/bm_g_polp_$i.out > /dev/null 2>&1
  echo "RESULT GOMD pol NVT PME tolpol 1e-8 dt 0.5: $(gomd_ms $O/bm_g_polp_$i.out) ms/step"
  $OPY $B/omm_port.py $B/data/mdinput_pol.npz time drude --precision mixed --steps 4000 2>&1 | grep -E "RESULT|Error|error"
  $OPY $B/omm_port.py $B/data/mdinput_pol.npz time amoeba --precision mixed --steps 400 2>&1 | grep -E "RESULT|Error|error"
  $OPY $B/omm_port.py $B/data/mdinput_pol.npz time amoeba --precision mixed --steps 400 --amoeba-cutoff 0.7 2>&1 | grep -E "RESULT|Error|error" | sed 's/RESULT/RESULT (AMOEBA real-space cutoff 0.7 nm)/'
done
EL="--input-dir $O/edl_lr_v2_seg001_restart --ref-dir ./pkg --restart-dir none --electrode-lower first:1792 --electrode-upper last:1792 --slab-height 205 --cpm-dv 2.0 --slab-dispersion"
for i in 1 2; do
  echo "== EDL round $i $(date +%H:%M)"
  $GPY -m gomd.main_scan $EL --steps 2000 --print-every 500 --out $O/bm_g_edlc_$i.out > /dev/null 2>&1
  echo "RESULT GOMD EDL classical CPM 2 V dt 0.5: $(gomd_ms $O/bm_g_edlc_$i.out) ms/step"
  $GPY -m gomd.main_scan $EL --polarizable --steps 600 --print-every 200 --out $O/bm_g_edlp_$i.out > /dev/null 2>&1
  echo "RESULT GOMD EDL polarizable CPM 2 V (dipole LR on, tolpol 1e-10) dt 0.5: $(gomd_ms $O/bm_g_edlp_$i.out) ms/step"
  $GPY -m gomd.main_scan $EL --polarizable --dipole-lr off --steps 600 --print-every 200 --out $O/bm_g_edlq_$i.out > /dev/null 2>&1
  echo "RESULT GOMD EDL polarizable CPM 2 V (APPLE&P, dipole LR off) dt 0.5: $(gomd_ms $O/bm_g_edlq_$i.out) ms/step"
  $OPY $B/omm_port.py $B/data/edl.npz time cls --cpm-dv 2 --precision mixed --steps 2000 2>&1 | grep -E "RESULT|Error|error|Exception" | sed 's/RESULT/RESULT EDL CPM 2 V/'
  $OPY $B/omm_port.py $B/data/edl.npz time drude --cpm-dv 2 --precision mixed --steps 2000 --no-drude-relax 2>&1 | grep -E "RESULT|Error|error|Exception" | sed 's/RESULT/RESULT EDL CPM 2 V/'
done
echo "== done $(date +%H:%M)"
