"""
Download a lion test image and run the pipeline validation.
"""
import requests
import os

# Download image
url = "https://upload.wikimedia.org/wikipedia/commons/thumb/f/f9/Lion_and_its_prey.jpg/320px-Lion_and_its_prey.jpg"
print(f"Downloading: {url}")
r = requests.get(url, stream=True, headers={"User-Agent": "Test/1.0"})
if r.status_code == 200:
    with open("/tmp/lion_test.jpg", "wb") as f:
        f.write(r.content)
    print(f"Saved, size={len(r.content)} bytes")
else:
    print(f"Failed: {r.status_code}")
