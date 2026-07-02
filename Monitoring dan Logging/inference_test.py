"""
inference_test.py
==================
Kriteria 4: Test script to send inference requests to the model serving endpoint.
Generates traffic for Prometheus/Grafana monitoring dashboards.

Usage:
    python inference_test.py                    # Send 20 requests
    python inference_test.py --count 100        # Send 100 requests
    python inference_test.py --continuous       # Continuous traffic
"""

import argparse
import json
import random
import time

import requests

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
INFERENCE_URL = "http://localhost:5001"

# Sample Melbourne Housing feature vectors for testing
SAMPLE_DATA = [
    {"Rooms": 2, "Type": 0, "Method": 2, "Distance": 2.5, "Postcode": 3067,
     "Bedroom2": 2.0, "Bathroom": 1.0, "Car": 1.0, "Landsize": 150.0,
     "Regionname": 2, "Propertycount": 4019},
    {"Rooms": 3, "Type": 0, "Method": 1, "Distance": 10.0, "Postcode": 3073,
     "Bedroom2": 3.0, "Bathroom": 2.0, "Car": 2.0, "Landsize": 600.0,
     "Regionname": 1, "Propertycount": 8870},
    {"Rooms": 4, "Type": 0, "Method": 2, "Distance": 15.0, "Postcode": 3150,
     "Bedroom2": 4.0, "Bathroom": 2.0, "Car": 2.0, "Landsize": 800.0,
     "Regionname": 4, "Propertycount": 10000},
    {"Rooms": 1, "Type": 1, "Method": 2, "Distance": 5.0, "Postcode": 3000,
     "Bedroom2": 1.0, "Bathroom": 1.0, "Car": 0.0, "Landsize": 0.0,
     "Regionname": 2, "Propertycount": 5000},
    {"Rooms": 5, "Type": 0, "Method": 0, "Distance": 20.0, "Postcode": 3030,
     "Bedroom2": 5.0, "Bathroom": 3.0, "Car": 3.0, "Landsize": 1200.0,
     "Regionname": 6, "Propertycount": 15000},
]


def send_prediction(url: str, data: dict) -> dict:
    """Send a single prediction request."""
    try:
        resp = requests.post(
            f"{url}/predict",
            json={"features": data},
            timeout=10,
        )
        return {"status": resp.status_code, "data": resp.json()}
    except requests.exceptions.ConnectionError:
        return {"status": 0, "error": "Connection refused - is the server running?"}
    except Exception as e:
        return {"status": 0, "error": str(e)}


def check_health(url: str) -> bool:
    """Check if the inference server is healthy."""
    try:
        resp = requests.get(f"{url}/health", timeout=5)
        data = resp.json()
        return data.get("status") == "healthy"
    except Exception:
        return False


def run_test(url: str, count: int = 20, delay: float = 0.5):
    """Send multiple prediction requests."""
    print("=" * 60)
    print("  Melbourne Housing - Inference Test")
    print(f"  Target: {url}")
    print(f"  Requests: {count}")
    print("=" * 60)

    # Health check
    healthy = check_health(url)
    print(f"\n  Health check: {'✓ Healthy' if healthy else '✗ Unhealthy'}")
    if not healthy:
        print("  [!] Server is not healthy. Start it with:")
        print("      python 'Monitoring dan Logging/7.inference.py'")
        return

    success = 0
    errors = 0
    latencies = []

    for i in range(count):
        sample = random.choice(SAMPLE_DATA)
        # Add some random noise for variety
        noisy_sample = {
            k: v + random.uniform(-0.1, 0.1) * v if isinstance(v, (int, float)) else v
            for k, v in sample.items()
        }
        # Ensure integer fields stay as integers
        for key in ["Rooms", "Type", "Method", "Postcode", "Regionname", "Propertycount"]:
            noisy_sample[key] = int(noisy_sample[key])

        start = time.time()
        result = send_prediction(url, noisy_sample)
        latency = time.time() - start

        if result["status"] == 200:
            success += 1
            latencies.append(latency)
            pred = result["data"].get("predictions", [None])[0]
            print(f"  [{i+1:>3}/{count}] ✓ Predicted: ${pred:,.0f} ({latency*1000:.0f}ms)")
        else:
            errors += 1
            err_msg = result.get("error", result.get("data", {}).get("error", "Unknown"))
            print(f"  [{i+1:>3}/{count}] ✗ Error: {err_msg}")

        time.sleep(delay)

    # Summary
    print(f"\n{'='*60}")
    print(f"  Results: {success}/{count} successful, {errors} errors")
    if latencies:
        avg_lat = sum(latencies) / len(latencies)
        min_lat = min(latencies)
        max_lat = max(latencies)
        print(f"  Avg latency: {avg_lat*1000:.0f}ms")
        print(f"  Min latency: {min_lat*1000:.0f}ms")
        print(f"  Max latency: {max_lat*1000:.0f}ms")
    print(f"{'='*60}")


def run_continuous(url: str, delay: float = 1.0):
    """Send continuous traffic until interrupted."""
    print("=" * 60)
    print("  Continuous Traffic Generator")
    print(f"  Target: {url}")
    print("  Press Ctrl+C to stop")
    print("=" * 60)

    count = 0
    while True:
        try:
            sample = random.choice(SAMPLE_DATA)
            result = send_prediction(url, sample)
            count += 1
            if result["status"] == 200:
                pred = result["data"].get("predictions", [None])[0]
                print(f"  [{count}] ✓ ${pred:,.0f}")
            else:
                print(f"  [{count}] ✗ Error")
            time.sleep(delay)
        except KeyboardInterrupt:
            print(f"\n  Stopped after {count} requests.")
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inference test client")
    parser.add_argument("--url", type=str, default=INFERENCE_URL,
                        help="Inference server URL")
    parser.add_argument("--count", type=int, default=20,
                        help="Number of requests to send")
    parser.add_argument("--delay", type=float, default=0.5,
                        help="Delay between requests (seconds)")
    parser.add_argument("--continuous", action="store_true",
                        help="Run continuously until interrupted")
    args = parser.parse_args()

    if args.continuous:
        run_continuous(args.url, args.delay)
    else:
        run_test(args.url, args.count, args.delay)
