# runs/

One directory per experiment, each holding a `config.yaml` that
`extends: ../../modal_infra/configs/base.yaml` and overrides only what it
changes. The directory name becomes the run name on the volume.

    python run.py train runs/cispo-eps5          # or runs/cispo-eps5/config.yaml
    python run.py logs cispo-eps5 -f
    python run.py list

Keep the diff from base minimal and write down what the arm is testing and what
it is being compared against -- an arm whose control is unstated is an arm
whose result cannot be read later.
