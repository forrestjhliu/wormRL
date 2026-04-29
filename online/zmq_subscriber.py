"""ZMQ subscriber for receiving neural data frames in online RL."""
import pickle
import time
from pathlib import Path
from typing import Optional, Dict, Generator
import threading

try:
    import zmq
except ImportError:
    zmq = None


class ZMQSubscriber:
    """ZMQ SUB socket subscriber for neural data frames."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 33091,
        timeout_ms: int = 5000,
    ):
        if zmq is None:
            raise RuntimeError("pyzmq is required: pip install pyzmq")

        self.host = host
        self.port = port
        self.timeout_ms = timeout_ms
        self.context = zmq.Context.instance()
        self.socket = self.context.socket(zmq.SUB)
        self.socket.setsockopt(zmq.RCVTIMEO, timeout_ms)
        self.socket.setsockopt(zmq.SUBSCRIBE, b"")

        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._buffer: Dict[int, dict] = {}
        self._lock = threading.Lock()

    def connect(self):
        """Connect to ZMQ publisher."""
        addr = f"tcp://{self.host}:{self.port}"
        self.socket.connect(addr)
        print(f"[ZMQSubscriber] Connected to {addr}")

    def receive(self, timeout_ms: Optional[int] = None) -> Optional[dict]:
        """
        Receive a single message.

        Returns:
            Message dict with keys: volume_name, frame_index, frame_time,
            neuron_pred_ids, fluorescence[N, 3]
        """
        timeout = timeout_ms if timeout_ms is not None else self.timeout_ms
        self.socket.setsockopt(zmq.RCVTIMEO, timeout)

        try:
            message = self.socket.recv_pyobj()
            return message
        except zmq.Again:
            return None

    def stream(self) -> Generator[dict, None, None]:
        """
        Generator that yields messages continuously.

        Yields:
            Message dict for each received frame.
        """
        self._running = True
        addr = f"tcp://{self.host}:{self.port}"
        print(f"[ZMQSubscriber] Streaming from {addr}")

        while self._running:
            msg = self.receive()
            if msg is not None:
                yield msg
            else:
                # Timeout - yield None to allow checking running status
                yield None

    def stop(self):
        """Stop the stream."""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self.close()

    def close(self):
        """Close the socket."""
        self.socket.close(linger=0)

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()


class ZMQSubscriberFile:
    """Read ZMQ messages from a pickle file (offline simulation)."""

    def __init__(self, pkl_path: str):
        self.pkl_path = Path(pkl_path)
        self._messages = []
        self._index = 0

    def load(self):
        """Load all messages from pickle file."""
        with self.pkl_path.open("rb") as f:
            while True:
                try:
                    msg = pickle.load(f)
                    self._messages.append(msg)
                except EOFError:
                    break
        print(f"[ZMQSubscriberFile] Loaded {len(self._messages)} messages from {self.pkl_path}")

    def stream(self, interval_ms: float = 33.3, loop: bool = False) -> Generator[dict, None, None]:
        """
        Generator that yields messages with specified interval.

        Args:
            interval_ms: Delay between messages in milliseconds
            loop: If True, loop indefinitely

        Yields:
            Message dict for each frame.
        """
        while True:
            for i, msg in enumerate(self._messages):
                yield msg
                if interval_ms > 0:
                    time.sleep(interval_ms / 1000.0)

            if not loop:
                break

    def __len__(self):
        return len(self._messages)
