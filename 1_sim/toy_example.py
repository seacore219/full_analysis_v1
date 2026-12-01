"""
Changes from original code:
- new args mainly for saving more data from current traces, spike times, causal links for branching ratio,
integration of noise, variable delays, and the addition of a kick protocol
- removed the generator option, kicks are better for criticality metrics
- big new chunk of code is a gradient raster showing the rise of the gate current, just a visualization thing.
"""
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import sys
import math
import argparse
import os  # for saving --save_spikes under a temporary name, then renaming
#import spcnc.tof_input_generator as tof_gen

parser = argparse.ArgumentParser(
                    prog='spcnc_toy_example',
                    description='prototype spiking network simulation',
                    epilog='')

def LinearPulse(t, t0 = 5.0e-9, width=0.5e-9, rise=1.0e-9, fall=0.5e-9):
  if (t-t0 < 0) or (t-t0 > width+fall+rise): 
    return 0
  if ((t-t0) > 0) and ((t - t0) < rise):
    # rising
    delta_t = t-t0
    #print(delta_t/rise)
    return delta_t/rise 
  if (t-t0 > width+rise) and (t-t0 <= width+fall+rise):
    # falling
    delta_t = (t0+width+fall+rise)-t
    #print(delta_t/fall)
    return (delta_t/fall) # Ohm 
  else: 
   return 1

def OutputPulse(t, t0=1e-9, tau=1.0e-9, mu0=0.2e-9):
  # tau is the decay of the exponetial
  # t0 is approximately the location of 50% peak on the leading edge
  return (1.0/(1.0 + math.exp(-(t - t0)/mu0)))*math.exp(- ((t - t0)/tau)) ### added to prevent a crash when e^-x = 0

"""
Units: can we default to us? 

There are two input pulses of fixed shape.
This defines the input currents 
"""

parser.add_argument("--output", help="output plots file name", default="toy_example" )
parser.add_argument("--Ib1init", help="I_b1 initial value in uA", type=float, default=16 )
parser.add_argument("--Ib2init", help="I_b1 initial value in uA", type=float, default=16 )
parser.add_argument("--I1sw", help="input ntron switching current in uA", type=float, default=20 )
parser.add_argument("--I2sw", help="output ntron switching current in uA", type=float, default=20 )
parser.add_argument("--split", help="current splitting fraction", type=float, default=0.1 )
#parser.add_argument("--generator", help="use tof generator" , action='store_true' )
parser.add_argument("--dt", help="delta t in ns, ignored if generator is used", type=float, default=5 )

parser.add_argument('--ib1', nargs=2, action='append', type=float, help='set node [0] input bias to value [1]')
parser.add_argument('--ib2', nargs=2, action='append', type=float, help='set node [0] output bias to value [1]')

parser.add_argument('--trace_node', type=int, default=4, help='matrix index of node for the gate-current trace plot (0=i1, 1=i2, 2=t1 ... 7=t6); default t3')
parser.add_argument('--tmax', type=float, default=100, help='simulated time in ns')
parser.add_argument('--max_step', type=float, default=1.0e-3, help='solver max step in ns (original: 1 ps)')
parser.add_argument('--rate', type=float, default=0, help='if > 0, each sensor clicks as a Poisson process with this rate (clicks/ns), replacing the 2 fixed clicks')
parser.add_argument('--sw_noise', type=float, default=0, help='std (uA) of U3 switching-current noise, redrawn each time U3 resets')
parser.add_argument('--seed', type=int, default=0, help='random seed for --rate and --sw_noise')
parser.add_argument('--save_spikes', default=None, help='save output spike times to this .npz file')
parser.add_argument('--no_plots', action='store_true', help='skip all plots (for sweeps)')
parser.add_argument('--record_parents', action='store_true', help='record which incoming pulses caused each spike (saved as "parents" with --save_spikes)')
parser.add_argument('--save_currents', action='store_true', help='also save t, the solver state (i_nw, i_loop per node), every node\'s gate current and the input-click times in the --save_spikes file')
parser.add_argument('--pulse_period', type=float, default=0, help='if > 0, perturbation protocol: every pulse_period ns force a random number (0..len(kick_nodes)) of --kick_nodes to spike')
parser.add_argument('--loop_delays', type=float, nargs=3, default=None, metavar=('T4T5', 'T4T6', 'T5T6'),
                    help='delays in ns of the three loop links (each used in both directions); default: all 5 ns')
parser.add_argument('--kick_jitter', type=float, default=0.0,
                    help='ns: each kicked node fires at the kick time + uniform(0, kick_jitter) instead of all at once')
parser.add_argument('--temp', type=float, default=0.0,
                    help='global "temperature" noise as a fraction f (e.g. 0.036): input AND output switching thresholds get SD f*Isw '
                         '(per 3 ns noise bin), each spike gets amplitude x(1 + f*N(0,1)) and link delays x(1 + f*N(0,1)); '
                         'overrides --sw_noise; 0 = off (original model)')
parser.add_argument('--temp_terms', default='in,out,amp,delay',
                    help='which --temp noise terms are on (comma list of in,out,amp,delay; default all). Without "in" the input threshold keeps --sw_noise')
parser.add_argument('--kick_burst', type=int, default=1, help='forced spikes per kicked node per kick (burst size)')
parser.add_argument('--burst_dt', type=float, default=5.0, help='ns between forced spikes in a burst (> 3 ns refractory + 2 ns pulse)')
parser.add_argument('--kick_nodes', type=int, nargs='+', default=[5, 6, 7], help='rows that the perturbation forces to spike (5,6,7 = t4,t5,t6)')
parser.add_argument('--noise_dt', type=float, default=0, help='if > 0, redraw every node\'s switching-noise offset every noise_dt ns (ongoing noise -> spontaneous firing)')
args = parser.parse_args()
TERMS = set(args.temp_terms.split(','))
assert TERMS <= {'in', 'out', 'amp', 'delay'}, args.temp_terms
if args.temp > 0 and 'in' in TERMS:  ### global noise: one fraction f sets every noise term; input threshold SD = f * I1sw
  args.sw_noise = args.temp*args.I1sw

print(args.ib1)

Inw1_sw = args.I1sw*1.0e-6  # input ntron switching current
Inw2_sw = args.I2sw*1.0e-6  # output ntron switching current

Ib1 = args.Ib1init*1.0e-6      # intial input ntron bias 
Ib2 = args.Ib2init*1.0e-6      # initial output ntron bias

# Transponder circuit paramters
Ls1 = 5 * 1.0e-9  # input ntron shunt inductance
Rs1 = 2           # input ntron shunt resistance
LT  = 150 * 1.0e-9# transponder loop inductance
RT0 = 3           # transponder loop resistance

Lnw   = 10 * 1.0e-9 # ntron channel inductance
Rnorm = 1000        # ntron channel normal state resistance 

recover_time1 = 3.0e-9
# Refractory period
ref_period = 0.003 *1.0e-6
# current in loop goes to zero when state goes to 1.


#  first two columns are inputs   
#                            i1  i2  t1  t2  t3  t4  t5  t6
delay = 1.0e-9* np.array([[  0 , 0 , 5 , 0 , 0 , 0 , 9 , 0],   # i1
                          [  0 , 0 , 0 , 5 , 0 , 0 , 0 , 5],   # i2
                          [  0 , 0 , 0 , 5 , 5 , 0 , 0 , 0],   # t1
                          [  0 , 0 , 5 , 0 , 5 , 0 , 0 , 0],   # t2
                          [  0 , 0 , 5 , 5 , 0 , 5 , 0 , 0],   # t3
                          [  0 , 0 , 0 , 0 , 0 , 0 , 5 , 5],   # t4
                          [  0 , 0 , 0 , 0 , 0 , 5 , 0 , 5],   # t5
                          [  0 , 0 , 0 , 0 , 0 , 5 , 5 , 0],   # t6
                          ])
if args.loop_delays:
  for (i, j), d in zip([(5, 6), (5, 7), (6, 7)], args.loop_delays): ### heterogeneous delay config
    delay[i, j] = delay[j, i] = d*1.0e-9
connectivity = np.minimum(1,np.ceil(delay))

print(np.shape(delay))
print(len(delay))

N_transponders = len(delay)

# state:  0 is superconducting, 1 is clicking, 2 is recovery
input_states = np.zeros(N_transponders)
output_states = np.zeros(N_transponders)

input_click_times = [[] for _ in range(N_transponders)]
output_click_times = [[] for _ in range(N_transponders)]

#output_click_times[0].append(10.0e-9)
#output_click_times[1].append(16.0e-9)

dt = 1.0e-9*args.dt
#if args.generator:
#  print("using generator")
#  ev = tof_gen.generate_tof_event()
#  dt = ev["tof"]



sensor_pulses = [[1.0e-9],[1.0e-9 + dt]]
rng = np.random.default_rng(args.seed) ### random number generator 
if args.rate > 0: ### rate = Poisson rate of the i1/i2 sensor clicks (clicks/ns), not of kicks
  sensor_pulses = [list(1.0e-9*np.cumsum(rng.exponential(1/args.rate, size=int(3*args.rate*args.tmax)+10))) for _ in range(2)]
  sensor_pulses = [[c for c in clicks if c < args.tmax*1.0e-9] for clicks in sensor_pulses]
pulse_times, pulse_sizes = np.array([]), np.array([], dtype=int)
if args.pulse_period > 0: ### each kick gets random size from 0-n nodes
  pulse_times = np.arange(args.pulse_period, args.tmax, args.pulse_period)*1.0e-9
  pulse_sizes = rng.integers(0, len(args.kick_nodes) + 1, len(pulse_times))
  sensor_pulses = [list(sensor_pulses[n]) if args.rate > 0 and n < 2 else [] for n in range(N_transponders)]  # keeps the --rate pulser drive during kicks (without --rate: no sensor clicks, as before)
  kick_spike_times = [[] for _ in range(N_transponders)]
  for tk, k in zip(pulse_times, pulse_sizes):
    for n in rng.choice(args.kick_nodes, k, replace=False):
      tf = tk + (rng.uniform(0, args.kick_jitter)*1.0e-9 if args.kick_jitter > 0 else 0.0)
      for j in range(args.kick_burst):  ### burst: kick_burst forced spikes, burst_dt apart
        sensor_pulses[n].append(tf + j*args.burst_dt*1.0e-9)
        kick_spike_times[n].append(tf + j*args.burst_dt*1.0e-9)
  sensor_pulses = [sorted(c) for c in sensor_pulses]

transponder_bias1  = Ib1*np.ones(N_transponders) # uA
transponder_bias2  = Ib2*np.ones(N_transponders) # uA

if args.ib1:
  for setting in args.ib1:
    #print(f"setting node {setting[0]} b1 = {setting[1]}")
    transponder_bias1[int(setting[0])] = setting[1]*1.0e-6
if args.ib2:
  for setting in args.ib2:
    transponder_bias2[int(setting[0])] = setting[1] *1.0e-6

sw_offset = args.sw_noise*1.0e-6*rng.standard_normal(N_transponders) ### one Gaussian draw kept per node with SD (e.g. 0.5uA)
noise_table = args.sw_noise*1.0e-6*rng.standard_normal((int(args.tmax/args.noise_dt)+2, N_transponders)) if args.noise_dt > 0 else None
### --temp: output-threshold noise (SD = f * I2sw) per noise bin; per-spike amplitude and delay factors drawn when a spike is made
noise_table2 = (args.temp*args.I2sw*1.0e-6*rng.standard_normal((int(args.tmax/args.noise_dt)+2, N_transponders))
                if args.temp > 0 and 'out' in TERMS and args.noise_dt > 0 else None)
sw_offset2 = (args.temp*args.I2sw*1.0e-6*rng.standard_normal(N_transponders) if args.temp > 0 and 'out' in TERMS and args.noise_dt <= 0
              else np.zeros(N_transponders))  # fixed per-node offset when there is no noise table
def spike_factors():  ### (amplitude factor, delay factor) of a new spike; (1, 1) without --temp, no random draw
  if args.temp <= 0:
    return 1.0, 1.0
  g, d = rng.standard_normal(2)
  return (max(0.0, 1.0 + args.temp*g) if 'amp' in TERMS else 1.0), (max(0.0, 1.0 + args.temp*d) if 'delay' in TERMS else 1.0)
noise_bin = [-1] 

# most of the output ntron goes into a shunt only this fraction goes to the connected inputs
transponder_current_divider = args.split

## Resistances emulating  firing of ntrons
transponder_Rnw_input = np.zeros(N_transponders) # input
transponder_RT_loop   = RT0*np.ones(N_transponders)  # output
transponder_input_gate_current = np.zeros(N_transponders) # input
transponder_source_current = np.zeros(N_transponders) # input

init_input_current  = transponder_bias1
init_loop_currents  = np.zeros(N_transponders)


transponder_initial_state =  np.empty((2*N_transponders), dtype=transponder_RT_loop.dtype)
transponder_initial_state[0::2] = init_input_current
transponder_initial_state[1::2] = init_loop_currents
#print(f"transponder_initial_state = {transponder_initial_state}")

# This matrix gives the columns
input_connections = [[] for _ in range(len(input_states))] 
input_delays = delay.T
for i,arow in enumerate(connectivity.T):
  for j,acol in enumerate(arow):
    if acol == 1:
      input_connections[i].append(j)

#print("input connections:")
#print(input_connections)

output_states = np.zeros(N_transponders)
#output_click_times = np.array([0 , 0, 0, 0 ,0]) ## could be array
output_click_times = [[] for _ in range(len(input_states))]
output_forced   = [[] for _ in range(N_transponders)]  # one flag per spike: True = forced by a kick, False = fired by the network
output_factors  = [[] for _ in range(N_transponders)]  # --temp: (amplitude factor, delay factor) per spike; (1, 1) otherwise
output_parents  = [[] for _ in range(N_transponders)]  ### for branching ratio, work in progress
pending_parents = [[] for _ in range(N_transponders)]


def RHS(t, x):
  # y[0] = di_{nw}/dt
  # y[1] = di_{loop}/dt
  nw_currents   = x[::2]  
  loop_currents = x[1::2]

  eps = 1.0e-11

  if args.noise_dt > 0: ### assigned noise offsets for every 3ns bin, making solver choose same offset no matter the direction of time it solves in
    k = min(int(t/(args.noise_dt*1.0e-9)), len(noise_table)-1) 
    if k != noise_bin[0]:
      sw_offset[:] = noise_table[k]
      if noise_table2 is not None: sw_offset2[:] = noise_table2[min(k, len(noise_table2)-1)]
      noise_bin[0] = k

  for n, clicks in enumerate(sensor_pulses):
    for i_click, sensor_click_t in enumerate(clicks[:1]): ### each call of RHS only checks the next scheduled forced spike, not all; simple optimization trick
      if( abs(t -sensor_click_t) <= eps ) :
        print(f"n = {n} i_click = {i_click} time {t} vs {sensor_click_t}")
        output_states[n] = 1
        # simple threshold model of ntron firing. 
        # OUTPUT Clicks
        output_click_times[n].append(t)#sensor_click_t) # or t?
        output_forced[n].append(True)  # forced spike
        output_factors[n].append(spike_factors())
        if args.record_parents: output_parents[n].append([]) ### lables cause, for branching ratio, work in progress
        sensor_pulses[n].pop(i_click)

  # Update the output currents for each transponder
  for i_out, output_state in enumerate(output_states):
    if output_states[i_out] == 1:
      # output state is firing
      # get last click time and determine if it is reset
      #print(f"output click: {i_out}, { output_click_times[i_out]}")
      tlast                       = output_click_times[i_out][len(output_click_times[i_out])-1]
      ## Simple nTron firing as a change in resistance
      transponder_RT_loop[i_out]  = RT0 + Rnorm*LinearPulse(t,t0=tlast,width=2.0e-9)
      # let the output state reset
      if t-tlast > ref_period:
        output_states[i_out] = 0
        print("resetting output ntron")
    if output_states[i_out] == 0:
      transponder_RT_loop[i_out] = RT0
      # output state is ready to fire, should it fire?
      if loop_currents[i_out] + transponder_bias2[i_out] > Inw2_sw + sw_offset2[i_out]:  ### sw_offset2 = 0 without --temp
        # simple threshold model of ntron firing. 
        print("output {}: click_t = {}".format(i_out, t))
        output_states[i_out] = 1
        output_click_times[i_out].append(t)
        output_forced[i_out].append(False)  # network spike
        output_factors[i_out].append(spike_factors())
        if args.record_parents: ### more branching ratio bookkeeping, work in progress
          output_parents[i_out].append(pending_parents[i_out]); pending_parents[i_out] = []

  # update the input currents
  # input
  for i_in, input_state in enumerate(input_states):
    if input_states[i_in] == 0:
      transponder_Rnw_input[i_in] = 0
      # get all the input pulses
      ntron_gate_current = 0
      transponder_input_gate_current[i_in] = 0
      pulses = [] ### collect parents of current input click, for branching ratio, work in progress
      for j_in in input_connections[i_in]:
        n_split = np.sum(connectivity[j_in])
        b2  = transponder_bias2[j_in]
        amp = b2*transponder_current_divider/n_split
        #print("{:d} input from {:d} biased at {}, output {}/{} = {}".format(i_in, j_in, b2, b2*transponder_current_divider, n_split ,amp))
        for click_t, (g_f, d_f) in zip(output_click_times[j_in][-20:], output_factors[j_in][-20:]): ### only keeping the last 20 spikes, minimal contribution from older ones; speeds up code
          click_delay         = input_delays[i_in][j_in]*d_f   ### d_f = g_f = 1 without --temp
          click_arrival       = click_t  + click_delay
          c = g_f*amp*OutputPulse(t, t0=click_arrival) ### bookkeeping of the contrubution of each input spike to the gate current 
          ntron_gate_current += c
          if args.record_parents and c > 0.01*amp: pulses.append((j_in, click_t, c))
          #print(f"input sum {i_in}: click_t = {click_t}, delay[{j_in}] = {click_delay}  ntron gate {ntron_gate_current}")
      # now for the internals of the transponder 
      transponder_source_current[i_in]     = nw_currents[i_in] + ntron_gate_current
      transponder_input_gate_current[i_in] = ntron_gate_current
      if nw_currents[i_in] + ntron_gate_current > Inw1_sw + sw_offset[i_in]:  ### add the noise contribution here
        # INPUT Clicks
        input_states[i_in] = 1
        input_click_times[i_in].append(t)
        if args.record_parents: ### more bookkeeping for br
          excess = nw_currents[i_in] + ntron_gate_current - (Inw1_sw + sw_offset[i_in])
          need = [(j, tc) for j, tc, c in pulses if c >= excess]
          pending_parents[i_in] = need if need else [(j, tc) for j, tc, c in pulses]
        #print("node {:d}: click_t = {}".format(i_in,t))
      # add staying dead for recovery time
    if input_states[i_in] == 1:
      #print(f"input fired at t={t}")
      latest_input_click = input_click_times[i_in][len(input_click_times[i_in])-1]
      if t-latest_input_click > ref_period:
        # reset
        print("input reset")
        input_states[i_in] = 0
        sw_offset[i_in] = args.sw_noise*1.0e-6*rng.standard_normal() ### redrawing the noise offset for the next input click
        #transponder_Rnw_input[i_in] = 0.0
      else: 
        # Turn on the loop resistance (effectivly the ntron gate-source resistance when firing)
        transponder_Rnw_input[i_in] = Rnorm*LinearPulse(t,t0=latest_input_click, width=1.0e-9)
  y = []
  for i_node,loop_cur in enumerate(loop_currents):
    i1  = transponder_bias1[i_node]
    inw = nw_currents[i_node]
    iloop = loop_cur
    Rnw =  transponder_Rnw_input[i_node]
    RT  = transponder_RT_loop[i_node]
    #if i_node == 2:
    #  print(f"{i_node} t={t}, Rnw = {Rnw},  RT = {RT}, in_total = {transponder_source_current[i_in]}")
    y1 = (-inw*Ls1*Rnw - i1*LT*Rs1 + iloop*LT*Rs1 + inw*LT*(Rnw + Rs1) + iloop*Ls1*RT)/(Lnw*(Ls1 - LT) - Ls1*LT)
    y2 = (-inw*Ls1*Rnw - i1*Lnw*Rs1 + iloop*Lnw*Rs1 + inw*Lnw*Rs1 + iloop*Lnw*RT + iloop*Ls1*RT)/(Lnw*(Ls1 - LT) - Ls1*LT)
    y.append(y1)
    y.append(y2)
  return y



def gate_trace(tt): ### rebuilds every node's gate current at the saved time points to plot the gate current trace
  g = np.zeros((N_transponders, len(tt)))
  for i_in in range(N_transponders):
    for j_in in input_connections[i_in]:
      amp = transponder_bias2[j_in]*transponder_current_divider/np.sum(connectivity[j_in])
      for click_t in output_click_times[j_in]:
        arrival = click_t + input_delays[i_in][j_in]
        w = (tt >= click_t) & (tt <= arrival + 60.0e-9)
        g[i_in, w] += [amp*OutputPulse(tk, t0=arrival) for tk in tt[w]]
  return g

def main() -> int:
  """ Prototype network simulation"""
  print(delay)
  #print(connectivity)
  #print(connectivity.T)
  
  #print("connectivity row sums give the number of loads for each output signal")
  #for acol in connectivity:
  #  print(np.sum(acol))
  ## transpose and sum to get number of connections to transponder output.
  #print("connectivity column sums give the number of inputs")
  #for acol in connectivity.T:
  #  print(np.sum(acol))

  #for acol in delay.T:
  #  print("col : {}\n".format(acol))

  t_pts = np.linspace(0, args.tmax*1.0e-9, num=int(10*args.tmax)) ### saves the solver state every 0.1 ns for plotting

  print(f"shunt/output current splilt: {transponder_current_divider}")

  print("Starting simulation")
  solution = solve_ivp(RHS, (0, args.tmax * 1.0e-9), transponder_initial_state, t_eval= t_pts, max_step = args.max_step*1.0e-9,
                       first_step = args.max_step*1.0e-9)  ### fixed first step: scipy's automatic first-step guess probes RHS far ahead (e.g. t = 1 us), and RHS records any kick scheduled exactly there, crashing the run
  if args.save_spikes: ### saves per-node spike times, run length, delay matrix, kick times/sizes and jitter; plus forced-spike times (kicks), causes (--record_parents) and currents (--save_currents)
    out = args.save_spikes if args.save_spikes.endswith('.npz') else args.save_spikes + '.npz'
    tmp = f"{out}.{os.getpid()}.{np.random.default_rng().integers(1 << 62)}.tmp"  # temporary name, renamed when complete: a run killed mid-save never leaves a broken file
    with open(tmp, 'wb') as fh:
      np.savez(fh, spikes=np.array([np.array(c) for c in output_click_times], dtype=object), tmax=args.tmax, delay=delay, pulse_times=pulse_times, pulse_sizes=pulse_sizes, kick_jitter=args.kick_jitter, temp=args.temp, temp_terms=args.temp_terms, kick_burst=args.kick_burst, burst_dt=args.burst_dt,
               **(dict(kick_spike_times=np.array([np.array(c) for c in kick_spike_times] + [None], dtype=object)[:-1]) if args.pulse_period > 0 else {}),
               **(dict(parents=np.array(output_parents + [None], dtype=object)[:-1]) if args.record_parents else {}),
               **(dict(t=solution.t, y=solution.y, gate=gate_trace(solution.t),
                       input_clicks=np.array([np.array(c) for c in input_click_times] + [None], dtype=object)[:-1]) if args.save_currents else {}),
               forced=np.array([np.array(c, dtype=bool) for c in output_forced] + [None], dtype=object)[:-1],  # forced/network flag per spike
               command=' '.join(sys.argv))  # the command that made this file, so sweep.py can tell if an existing file used the same settings
    os.replace(tmp, out)
  if args.no_plots:
    return 0

  fig, axs = plt.subplots(6)
  #fig.suptitle('Vertically stacked subplots')
  axs[0].plot(solution.t/1.0e-9, solution.y[4]/1.0e-6, label='gate 2')
  axs[1].plot(solution.t/1.0e-9, solution.y[5]/1.0e-6, 'r',label='loop 2')
  axs[2].plot(solution.t/1.0e-9, solution.y[6]/1.0e-6, label='gate 3')
  axs[3].plot(solution.t/1.0e-9, solution.y[7]/1.0e-6, 'r',label='loop 3')
  axs[4].plot(solution.t/1.0e-9, solution.y[8]/1.0e-6, label='gate 4')
  axs[5].plot(solution.t/1.0e-9, solution.y[9]/1.0e-6, 'r',label='loop 4')
  #axs[2].plot(solution.t/1.0e-9, solution.y[4]/1.0e-6, label='input 3')
  #axs[2].plot(solution.t/1.0e-9, solution.y[5]/1.0e-6, label='loop 3')
  #axs[3].plot(solution.t/1.0e-9, solution.y[6]/1.0e-6, label='input 3')
  #axs[3].plot(solution.t/1.0e-9, solution.y[7]/1.0e-6, label='loop 3')

  axs[0].annotate(f"dt={dt//1.0e-9}, \nb1={transponder_bias1/1.0e-6}, \nb2={transponder_bias2/1.0e-6}", xycoords="subfigure points",xy=(1,1))

  axs[0].legend()
  axs[1].legend()
  axs[2].legend()
  axs[3].legend()
  axs[4].legend()
  axs[5].legend()

  for ax in axs.flat:
    ax.set(xlabel='time [ns]',ylabel='current [uA]')

  # Hide x labels and tick labels for top plots and y ticks for right plots.
  for ax in axs.flat:
    ax.label_outer()
  #plt.legend()
  plt.savefig(f"../results/{args.output}.png", bbox_inches='tight',dpi=200)
  plt.savefig(f"../results/{args.output}.pdf", format="pdf", bbox_inches='tight',dpi=200)

  #print(solution.y)
  print(f"solution status {solution.status}")
  #plt.show()

  t   = solution.t ### plotting code for the spike gradient raster; not sure if this is useful yet but I was curious to see how many current buildups actually led to spikes
  tns = t/1.0e-9
  names = ['i1', 'i2'] + [f't{k}' for k in range(1, N_transponders-1)]
  gate_parts = [dict() for _ in range(N_transponders)]
  gate_current = np.zeros((N_transponders, len(t)))
  for i_in in range(N_transponders):
    for j_in in input_connections[i_in]:
      amp  = transponder_bias2[j_in]*transponder_current_divider/np.sum(connectivity[j_in])
      part = np.zeros(len(t))
      for click_t in output_click_times[j_in]:
        arrival = click_t + input_delays[i_in][j_in]
        part += np.array([amp*OutputPulse(tk, t0=arrival) if tk >= click_t else 0.0 for tk in t])
      gate_parts[i_in][j_in] = part
      gate_current[i_in] += part

  print("output (spike) click times [ns]:")
  for n in range(N_transponders):
    print(f"  {names[n]}: {np.round(np.array(output_click_times[n])/1.0e-9, 2)}")

  fig, ax = plt.subplots(figsize=(8, 3.5))
  for n in range(N_transponders):
    ax.vlines(np.array(output_click_times[n])/1.0e-9, n-0.4, n+0.4, color='k', lw=2,
              label='output click (spike)' if n == 0 else None)
    if input_click_times[n]:
      ax.plot(np.array(input_click_times[n])/1.0e-9, [n-0.45]*len(input_click_times[n]), 'v', color='tab:red', ms=4,
              label='input (gate) click' if not any(input_click_times[:n]) else None)
  for y in (1.5, 4.5):
    ax.axhline(y, color='0.8', ls='--', lw=0.8)
  ax.set_yticks(range(N_transponders), names)
  ax.set_ylim(N_transponders-0.5, -0.5)
  ax.set(xlim=(0, tns[-1]), xlabel='time [ns]', title='spike raster')
  ax.legend(loc='upper right', fontsize=8, frameon=False)
  plt.savefig(f"../results/{args.output}_raster.png", bbox_inches='tight', dpi=200)
  plt.savefig(f"../results/{args.output}_raster.pdf", bbox_inches='tight')

  n = args.trace_node
  inw = solution.y[2*n]
  fig, axs2 = plt.subplots(2, sharex=True, figsize=(8, 5))
  for j_in, part in gate_parts[n].items():
    axs2[0].plot(tns, part/1.0e-6, '--', label=f'from {names[j_in]}')
  axs2[0].plot(tns, gate_current[n]/1.0e-6, 'k', lw=1.5, label='summed gate current')
  axs2[0].axhline((Inw1_sw - transponder_bias1[n])/1.0e-6, color='r', ls=':', label='needed to switch (I1sw - Ib1)')
  axs2[0].set(ylabel='gate current [uA]', title=f'{names[n]}: gate current')
  axs2[0].legend(fontsize=8, frameon=False)
  axs2[1].plot(tns, inw/1.0e-6, color='0.5', label='channel current i_nw')
  axs2[1].plot(tns, (inw + gate_current[n])/1.0e-6, 'k', label='i_nw + gate')
  axs2[1].axhline(Inw1_sw/1.0e-6, color='r', ls=':', label='I1sw (threshold)')
  for k, tc in enumerate(input_click_times[n]):
    axs2[1].axvline(tc/1.0e-9, color='r', alpha=0.4, label='input click' if k == 0 else None)
  axs2[1].set(xlabel='time [ns]', ylabel='current [uA]')
  axs2[1].legend(fontsize=8, frameon=False)
  plt.savefig(f"../results/{args.output}_gate_trace_{names[n]}.png", bbox_inches='tight', dpi=200)
  plt.savefig(f"../results/{args.output}_gate_trace_{names[n]}.pdf", bbox_inches='tight')

  gmax  = gate_current.max() if gate_current.max() > 0 else 1.0
  shade = gate_current/gmax
  for n in range(N_transponders):
    for tc in input_click_times[n]:
      shade[n][(t > tc) & (t <= tc + ref_period)] = 0
  fig, ax = plt.subplots(figsize=(8, 3.5))
  im = ax.imshow(shade, aspect='auto', cmap='Greys', vmin=0, vmax=1, interpolation='nearest',
                 extent=(tns[0], tns[-1], N_transponders-0.5, -0.5))
  for n in range(N_transponders):
    ax.vlines(np.array(output_click_times[n])/1.0e-9, n-0.5, n+0.5, color='red', lw=1.8,
              label='output click (spike)' if n == 0 else None)
    ax.vlines(np.array(input_click_times[n])/1.0e-9, n-0.5, n+0.5, color='red', lw=0.8, ls=':',
              label='input (gate) click' if n == 2 else None)
  ax.legend(loc='upper center', fontsize=8, frameon=False, ncol=2, bbox_to_anchor=(0.5, -0.15))
  for y in (1.5, 4.5):
    ax.axhline(y, color='0.8', ls='--', lw=0.8)
  ax.set_yticks(range(N_transponders), names)
  ax.set(xlabel='time [ns]', title='gradient raster: gate current (white = 0, black = max)')
  fig.colorbar(im, ax=ax, label=f'gate current / {gmax/1.0e-6:.2f} uA', pad=0.01)
  plt.savefig(f"../results/{args.output}_gradient_raster.png", bbox_inches='tight', dpi=200)
  plt.savefig(f"../results/{args.output}_gradient_raster.pdf", bbox_inches='tight')

  return 0

if __name__ == '__main__':
  sys.exit(main())