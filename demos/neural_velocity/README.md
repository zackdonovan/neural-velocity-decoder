# Decode later-trial hand velocity

Use a trusted full Git checkout and Python 3.12. From the repository root in a virtual environment:

    python -m pip install -r demos/neural_velocity/requirements.txt
    python -I -B demos/neural_velocity/demo.py /absolute/new-result

Open report.html for a velocity trace and comparison table. report.json records RMSE in mm/s and the first prediction. velocities.npz contains trial and bin identifiers with observed and decoded velocities. Use a new output directory for each run.

The replay validates the packaged data and checkpoints, then decodes seven-bin spike-count histories from 90 M1 units. Counts-only history ridge and temporal convolutional predictions use the same 344 later trials. In a separate comparison both have access to the same fitting-set condition-and-phase template. A single mixing weight per estimator is chosen on earlier validation trials. Eight overlapping windows per trial share offline movement alignment.

This is checkpoint inference on the Jenkins recording of 25 September 2009. The packaged arrays derive from Churchland and Kaufman's MC_Maze, DANDI 000128 v0.220113.0400, CC BY 4.0. See [data attribution](../../DATA_ATTRIBUTION.md) for credit, transformations and source details.
