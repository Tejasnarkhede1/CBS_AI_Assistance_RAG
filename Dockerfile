## set base image (python official base image)
FROM python:3.10-slim

##set workdir
WORKDIR /app

## copy requirement.txt
COPY requirement.txt .

##intall dependencies
RUN pip intall -r requirements.txt 
