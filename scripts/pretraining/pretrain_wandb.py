"""Start the native W&B backend before importing the CUDA training stack."""
import os
import argparse
from pathlib import Path

import yaml

if __name__=='__main__':
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--config')
    args,_=parser.parse_known_args()
    config=yaml.safe_load(Path(args.config).read_text()) if args.config else {}
    tracking=config.get('wandb',{})
    if tracking.get('mode'):
        os.environ['WANDB_MODE']=str(tracking['mode'])
    if int(os.environ.get('RANK','0'))==0 and tracking.get('enabled',bool(tracking.get('project') or os.environ.get('WANDB_PROJECT'))):
        import wandb
        wandb.setup()
    from ehr_state.training.pretrain import main
    raise SystemExit(main())
