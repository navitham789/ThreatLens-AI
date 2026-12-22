
import argparse
import threading
import time
import os

import requests

from scapy.sendrecv import AsyncSniffer
from scapy.all import TCP

from cicflowmeter.flow_session import FlowSession, EXPIRED_UPDATE
from cicflowmeter.utils import get_logger

from network_capture.feature_mapper import map_flow_features


API_URL = os.getenv(
    "THREATLENS_API_URL",
    "http://127.0.0.1:8000/predict"
)

GC_INTERVAL = 1.0
API_TIMEOUT = (3, 5)


class ThreatLensFlowSession(FlowSession):

    def __init__(self, api_url):

        self.api_url = api_url

        super().__init__(
            output_mode="url",
            output=api_url
        )

        self.output_writer = None
        self.logger = get_logger(False)
        self._lock = threading.Lock()

        self.processed_count = 0
        self.detected_count = 0
        self.failed_count = 0

    def analyse_flow(self, flow):

        try:
            raw_features = flow.get_data()

            cwr_count = sum(
                1
                for packet, direction in flow.packets
                if TCP in packet
                and bool(int(packet[TCP].flags) & 0x80)
            )

            mapped = map_flow_features(
                raw_features,
                cwr_count
            )

            features = {
                key: float(value)
                for key, value in mapped.iloc[0].items()
            }

            response = requests.post(
                self.api_url,
                json={"features": features},
                timeout=API_TIMEOUT
            )

            response.raise_for_status()

            payload = response.json()
            detection_record = payload["detections"][0]
            result = detection_record["detection"]

            detection_id = detection_record.get("detection_id")

            self.processed_count += 1

            if result.get("status") != "BENIGN":
                self.detected_count += 1

            probability = result.get(
                "random_forest_attack_probability"
            )

            print("\n" + "=" * 55)
            print("THREATLENS AI - LIVE DETECTION")
            print("=" * 55)
            print("Detection ID :", detection_id)
            print("Status       :", result.get("status"))
            print("Attack Type  :", result.get("attack_type"))

            if probability is not None:
                print(
                    "RF Attack Probability:",
                    f"{float(probability) * 100:.2f}%"
                )
            else:
                print("RF Attack Probability: Not available")

            print(
                "RF Prediction:",
                result.get("random_forest_prediction")
            )

            print(
                "IF Anomaly   :",
                result.get("isolation_forest_anomaly")
            )

            print("Reason       :", result.get("reason"))
            print("=" * 55)

        except KeyboardInterrupt:

            self.failed_count += 1
            print("\n[FLOW INTERRUPTED] Current flow skipped during shutdown.")

        except Exception as error:

            self.failed_count += 1
            print("\n[FLOW ERROR]", repr(error))

    def garbage_collect(self, latest_time):

        completed_flows = []

        with self._lock:

            keys = list(self.flows.keys())

            for key in keys:

                flow = self.flows.get(key)

                if flow is None:
                    continue

                if (
                    latest_time is not None
                    and latest_time - flow.latest_timestamp < EXPIRED_UPDATE
                    and flow.duration < 90
                ):
                    continue

                completed = self.flows.pop(key, None)

                if completed is not None:
                    completed_flows.append(completed)

        for flow in completed_flows:
            self.analyse_flow(flow)

    def flush_flows(self):

        with self._lock:

            remaining = list(self.flows.values())
            self.flows.clear()

        total = len(remaining)

        print(f"\n[FLUSH] Processing {total} remaining flows...")

        for index, flow in enumerate(remaining, start=1):

            print(f"[FLUSH] Flow {index}/{total}")
            self.analyse_flow(flow)

        print("[FLUSH] Pending flow processing completed.")


def start_periodic_gc(session):

    stop_event = threading.Event()

    def gc_loop():

        while not stop_event.wait(GC_INTERVAL):

            try:
                session.garbage_collect(time.time())

            except Exception as error:
                print("[GC ERROR]", repr(error))

    thread = threading.Thread(
        target=gc_loop,
        daemon=True,
        name="ThreatLens-Flow-GC"
    )

    thread.start()

    return stop_event, thread


def main():

    parser = argparse.ArgumentParser(
        description="ThreatLens AI Live Network Monitoring"
    )

    parser.add_argument(
        "--interface",
        required=True,
        help="Network interface name"
    )

    parser.add_argument(
        "--api",
        default=API_URL,
        help="Backend prediction endpoint"
    )

    args = parser.parse_args()

    session = ThreatLensFlowSession(args.api)

    stop_event, gc_thread = start_periodic_gc(session)

    sniffer = AsyncSniffer(
        iface=args.interface,
        filter="ip and (tcp or udp)",
        prn=session.process,
        store=False
    )

    started = False

    print("\n" + "=" * 55)
    print("THREATLENS AI - LIVE NETWORK MONITOR")
    print("=" * 55)
    print("Interface :", args.interface)
    print("Backend   :", args.api)
    print("Status    : Starting...")
    print("=" * 55)

    try:

        sniffer.start()
        started = True

        print("[ACTIVE] Network monitoring started.")
        print("[INFO] Press Ctrl+C to stop monitoring safely.")

        while sniffer.running:
            time.sleep(0.5)

    except KeyboardInterrupt:

        print("\n[STOPPING] Shutdown requested by user...")

    except Exception as error:

        print("\n[CAPTURE ERROR]", repr(error))

    finally:

        print("\n[CLEANUP] Stopping packet capture...")

        # Stop packet capture first.
        if started:

            try:
                if sniffer.running:
                    sniffer.stop(join=False)

                sniffer.join()

                print("[CLEANUP] Packet capture stopped.")

            except Exception as error:
                print("[SNIFFER CLEANUP ERROR]", repr(error))

        # Stop garbage collection and wait for its current
        # API request to finish or time out.
        print("[CLEANUP] Stopping background GC...")

        stop_event.set()
        gc_thread.join()

        print("[CLEANUP] Background GC stopped.")

        # Process remaining flows after background GC stops.
        try:
            session.flush_flows()

        except Exception as error:
            print("[FLOW FLUSH ERROR]", repr(error))

        print("\n" + "=" * 55)
        print("THREATLENS AI - CAPTURE SUMMARY")
        print("=" * 55)
        print("Processed flows :", session.processed_count)
        print("Non-benign flows:", session.detected_count)
        print("Failed flows    :", session.failed_count)
        print("Monitoring stopped.")
        print("=" * 55)


if __name__ == "__main__":
    main()
