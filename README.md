# Small-loop criticality

This is the second version of my repo investigating proximity to criticality in a small, 3 transponder loop. The folders are numbered in order of inner to outermost codes.

Metric codes such as d2, branching ratio, powerlaw relaxation, and the core model (appart from a few changes) were hand-coded and taken from published sources.
Implementation codes agglomerating metric codes and picking settings (such as the 3_analysis codes), wrappers allowing the sweeping of multiple parameters (such as sweep.py, the 2_nrp folder codes, and 5_kinouchi codes), and plots are all AI generated but checked.

### 1_sim: These are the codes that actually generate data. They are never changed to run jobs; only to change properties of the model or to fix bugs 
- contains the original version of the network that Whit made in the "original_code" folder, 
- "sweep.py" writes up data for every configuration,
- "toy_example.py" is the modified version of whit's code, adding kicks (an option to force-fire a certain number of nodes (gaussian, set to affect only ib1 or the whole network with the temperature mode), a log of branching processes to calculate causal branching ratio, and some visualization codes at the end)

## How to use: 

### First, use the 2_nrp codes
2_nrp: all the codes to make the simulations run, communicate logs, and make retreival easier.
- "make_sweep.py" is the first setup code; this is the one to configure and everything runs on its own from there. 
    Configure the settings you want for your sweep, it will make the appropriate yaml file to run one job with kicks and one without for each value in the sweep. 
    python3 2_nrp/make_sweep.py to make the yaml
-  "launch.sh" will upload the updated files and launch the job. Disk space has already been configured for our namespace
    ./2_nrp/launch.sh 2_nrp/jobs/<NAME>.yaml to launch the job
- "status.sh" gives the summary kubernetes commands to check job progress; easier than memorizing the specific calls
    ./2_nrp/status.sh will give you the number of pods running, the number of failed jobs, the number of completed jobs, and the last 5 log lines
- "fetch.sh" does everything to import all the data back to your local machine
    ./2_nrp/fetch.sh <NAME> to retrieve data

### Then, use the 3_analysis codes
- "run_analysis.py" finds the json files and runs the metrics for each setting ran in the sweep
    first, change the name of the sweep on line 17: SWEEPS = ["data/<NAME>"]
    python3 3_analysis/run_analysis.py to get the json files with all metrics.
- "load_data.py" is called by run_analysis.py to sort files, separates the kick run files from the non-kick files
- "metrics.py" is then called by run_analysis to get the raw codes for all the various metrics

### Finally, use the 4_plot codes
- "criticality_summary.py" gets the multi-pannel summary for all the non-kick metrics
   change the name of the sweep on line 13: RESULTS = "<NAME>"
   python3 4_plots/criticality_summary.py to get the png
- "kick_summary.py" gets the multi-pannel summary for all the kick metrics
    change the name of the sweep on line 13: RESULTS = "<NAME>"
   python3 4_plots/kick_summary.py to get the png

My 5_Kinouchi code is still a work in progress but it runs well locally just by calling "KinouchiLIF.py" then "analyze_kinouchi" once the sims finish.
To get the same exact summary plots, do RESULTS = "kinouchi" for line 13 in the two plot codes.

## Workflow summary

```bash
pip install -r requirements.txt
python3 2_nrp/make_sweep.py                    # edit NAME, PARAM, VALUES first; writes 2_nrp/jobs/<NAME>.yaml
./2_nrp/launch.sh 2_nrp/jobs/<NAME>.yaml 
./2_nrp/status.sh                              # optional, for updates on how jobs are running
./2_nrp/fetch.sh <NAME>                        
python3 3_analysis/run_analysis.py             # l17: SWEEPS = ["data/<NAME>"]
python3 4_plots/criticality_summary.py         # l13: RESULTS = "<NAME>"
python3 4_plots/kick_summary.py                # l13: RESULTS = "<NAME>"

python3 5_kinouchi/KinouchiLIF.py && python3 5_kinouchi/analyze_kinouchi.py
python3 4_plots/criticality_summary.py         # RESULTS = "kinouchi"
```