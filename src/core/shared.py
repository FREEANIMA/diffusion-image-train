from .runtime import runtime_settings
from queue import Queue
from dataclasses import dataclass, field
from .constants import BUCKETS
from .state import monitor

con = runtime_settings()

@dataclass
class Q:
    bucket_q: dict[str, Queue] = field(
        default_factory=lambda: {key: Queue(maxsize=con.bucket_q_size) for key in BUCKETS}
    )
    batch_q: Queue = field(default_factory=lambda: Queue(maxsize=con.batch_q_size))

q = Q()

monitor.q_labels[id(q.batch_q)] = "batch_q"
for key, bq in q.bucket_q.items():
    monitor.q_labels[id(bq)] = f"bucket_q/{key}"