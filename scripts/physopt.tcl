# Copyright (c) 2026 Jose Nunez-Yanez
# SPDX-License-Identifier: Apache-2.0
# Run by scripts/link.sh, which sets ROUTED_DCP, when the v++ link misses timing.
# Post-route physical optimization of the routed v++ checkpoint (WNS -0.032 ns at 300 MHz,
# failing paths: dma_hls dataflow ap_done -> ap_sync ready registers).
open_checkpoint $::env(ROUTED_DCP)
report_timing_summary -no_header -no_detailed_paths -file before.rpt
phys_opt_design -directive AggressiveExplore
set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
puts "WNS after phys_opt AggressiveExplore: $wns"
if {$wns < 0} {
    route_design -directive AggressiveExplore -tns_cleanup
    phys_opt_design -directive AggressiveFanoutOpt
    set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
    puts "WNS after re-route + fanout phys_opt: $wns"
}
report_timing_summary -no_header -max_paths 10 -file after.rpt
report_route_status -file route_status.rpt
write_checkpoint -force postroute_physopt.dcp
puts "FINAL_WNS $wns"
