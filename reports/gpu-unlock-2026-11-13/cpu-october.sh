#!/usr/bin/env bash
# Временно вернуть CPU в состояние октябрьского бенча (до cpu-powersave) и обратно.
#   sudo ./cpu-october.sh apply    остановить cpu-powersave, все CPU online, SMT on, schedutil, EPB 6
#   sudo ./cpu-october.sh restore  снова запустить cpu-powersave (eco mode выставит своё)
set -euo pipefail
CPU=/sys/devices/system/cpu

case ${1:-} in
apply)
	systemctl stop cpu-powersave.service
	echo on > $CPU/smt/control
	for c in $CPU/cpu[0-9]*; do [[ -w $c/online ]] && echo 1 > $c/online; done
	for f in $CPU/cpu[0-9]*/cpufreq/scaling_governor; do echo schedutil > $f; done
	for f in $CPU/cpu[0-9]*/power/energy_perf_bias; do echo 6 > $f; done
	;;
restore)
	systemctl start cpu-powersave.service
	;;
*) echo "usage: $0 apply|restore" >&2; exit 1 ;;
esac
echo "online: $(<$CPU/online)  SMT: $(<$CPU/smt/control)  governor: $(cat $CPU/cpu*/cpufreq/scaling_governor | sort | uniq -c | xargs)  EPB: $(<$CPU/cpu0/power/energy_perf_bias)"
