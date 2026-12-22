# One out-of-context Vivado run of decoder_wrap at one clock period: synth, place, route, reports.
# Non-project batch mode. Called by scripts/synth_sweep.py, with the working directory set to out_dir.
#
#   vivado -mode batch -source scripts/synth.tcl -tclargs <part> <period_ns> <Q> <MAX_ITER> <threads> <out_dir> <vhdl files...>
#
# The VHDL files must be absolute paths, in compile order (bp_pkg, blocks, code_pkg, decoder_top, decoder_wrap).

if {[llength $argv] < 7} {
    error "usage: -tclargs <part> <period_ns> <Q> <MAX_ITER> <threads> <out_dir> <vhdl files...>"
}
lassign $argv part period q max_iter threads out_dir
set srcs [lrange $argv 6 end]
file mkdir $out_dir
set t0 [clock seconds]

# Fewer threads lowers peak memory (WSL is capped at 6 GB); only place, route and timing analysis use them
set_param general.maxThreads $threads

# --- Sources and constraints ---
read_vhdl -vhdl2008 $srcs

# HD.CLK_SRC: out of context there is no real clock buffer, so say the clock comes from a global BUFG
# (realistic clock-tree delay and skew instead of an ideal clock)
set xdc [file join $out_dir clock.xdc]
set f [open $xdc w]
puts $f "create_clock -period $period -name clk \[get_ports clk\]"
puts $f "set_property HD.CLK_SRC BUFGCTRL_X0Y0 \[get_ports clk\]"
close $f
read_xdc $xdc

# --- Flow: default directives, an untuned baseline ---
synth_design -top decoder_wrap -part $part -mode out_of_context -generic Q=$q -generic MAX_ITER=$max_iter
opt_design
place_design
phys_opt_design
route_design

# --- Reports ---
report_timing_summary -file [file join $out_dir timing_summary.rpt]
report_timing -delay_type max -max_paths 10 -file [file join $out_dir timing_paths.rpt]
report_utilization -file [file join $out_dir utilization.rpt]
report_utilization -hierarchical -file [file join $out_dir utilization_hier.rpt]
write_checkpoint -force [file join $out_dir post_route.dcp]

# --- summary.txt for the driver ---
# Slacks from the Design Timing Summary table: the line two below the WNS(ns) header holds
# WNS TNS (fail) (total) WHS THS (fail) (total) WPWS TPWS (fail) (total)
set lines [split [report_timing_summary -return_string -no_detailed_paths] "\n"]
set hdr [lsearch -regexp $lines {^\s*WNS\(ns\)\s+TNS\(ns\)}]
set vals [regexp -all -inline {\S+} [lindex $lines [expr {$hdr + 2}]]]

set crit [get_timing_paths -delay_type max -max_paths 1]

set f [open [file join $out_dir summary.txt] w]
puts $f "part=$part"
puts $f "period_ns=$period"
puts $f "q=$q"
puts $f "max_iter=$max_iter"
puts $f "threads=$threads"
puts $f "wns_ns=[lindex $vals 0]"
puts $f "tns_ns=[lindex $vals 1]"
puts $f "whs_ns=[lindex $vals 4]"
puts $f "ths_ns=[lindex $vals 5]"
puts $f "wpws_ns=[lindex $vals 8]"
puts $f "tpws_ns=[lindex $vals 9]"
puts $f "crit_start=[get_property STARTPOINT_PIN $crit]"
puts $f "crit_end=[get_property ENDPOINT_PIN $crit]"
puts $f "crit_levels=[get_property LOGIC_LEVELS $crit]"
puts $f "crit_datapath_ns=[get_property DATAPATH_DELAY $crit]"
puts $f "crit_logic_ns=[get_property DATAPATH_LOGIC_DELAY $crit]"
puts $f "crit_net_ns=[get_property DATAPATH_NET_DELAY $crit]"
puts $f "runtime_s=[expr {[clock seconds] - $t0}]"
close $f
