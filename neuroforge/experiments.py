from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path


@dataclass
class Experiment:
    run_id:str
    model:str
    parameters:dict
    metrics:dict
    created_at:str

class ExperimentTracker:
    def __init__(self,path="artifacts/experiments.jsonl"):
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True)
    def log(self,run_id,model,parameters,metrics):
        item=Experiment(run_id,model,parameters,metrics,datetime.now(UTC).isoformat())
        with self.path.open("a") as f:f.write(json.dumps(asdict(item))+"\n")
        return item
    def runs(self):
        if not self.path.exists():return []
        return [json.loads(x) for x in self.path.read_text().splitlines() if x.strip()]
