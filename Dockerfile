# CPU stages. The scripts expect the code in ~/rogii and the data in /data/rogii.
#   docker build -t rogii2 . && docker run -it --shm-size=130g -v /path/to/data:/data rogii2
FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 unzip git && rm -rf /var/lib/apt/lists/*
WORKDIR /root/rogii
COPY requirements-cpu.txt .
RUN pip install --no-cache-dir -r requirements-cpu.txt
COPY . .
CMD ["bash"]
