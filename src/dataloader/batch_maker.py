import torch
import time
from src.core import con, get, put, thread_start, q, monitor_stop

class BatchMaker:
    def __init__(self):
        self.q_size = con.batch_size

    def distribute(self, items: list[dict]) -> bool:
        batch = {
            "image": torch.concat([item["latent"] for item in items], dim=0),
            "filename": [item["filename"] for item in items],
            "prompts": [item["prompt"] for item in items],
            "H": items[0]["H"],
            "W": items[0]["W"],
        }
        
        return put(q=q.batch_q, data=batch, label="batch_q", stall_limit=con.stall_limit)
                
    @monitor_stop("batch_maker")
    def batch_maker(self, chunk) -> bool:
        (key, q_in), = chunk
        label = f"bucket_q/{key}"

        if q_in.qsize() < self.q_size:
            time.sleep(0.05)
            return True

        items = []
        for _ in range(self.q_size):
            ok, item = get(q=q_in, label=label, stall_limit=con.stall_limit)
            if not ok:
                return False
            items.append(item)

        return self.distribute(items)
    
    def start(self):
        items = list(q.bucket_q.items())
        return thread_start(
            target=self.batch_maker,
            chunk=items,
            number=len(items), 
        )