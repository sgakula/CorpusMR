# On-demand GPU server for the demo

The always-on front server (AWS Lightsail in our setup) (page, HTTPS, videos) starts this EC2 instance when a search arrives, answers on its own
CPU until the GPU's `/health` responds, then sends searches here. The instance powers itself off after 30 idle minutes
(or 8 h of uptime). At most 12 starts in 24 h. Each server has its own $5 Gemini cap.

Create once (AWS CLI with your own credentials, us-east-1). `FRONT_IP` is the front server's fixed address.

```bash
# 1. Firewall: only the Lightsail server may reach port 8000. No SSH rule: use Session Manager or EC2 Instance Connect.
VPC=$(aws ec2 describe-vpcs --filters Name=is-default,Values=true --query 'Vpcs[0].VpcId' --output text)
SG=$(aws ec2 create-security-group --group-name corpusmr-gpu --description "CorpusMR GPU demo" --vpc-id $VPC --query GroupId --output text)
aws ec2 authorize-security-group-ingress --group-id $SG --protocol tcp --port 8000 --cidr $FRONT_IP/32

# 2. A g4dn.xlarge (T4) with NVIDIA drivers. Shutdown behavior "stop" is what makes the idle power-off safe.
AMI=$(aws ec2 describe-images --owners amazon --filters 'Name=name,Values=Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04)*' \
      --query 'sort_by(Images,&CreationDate)[-1].ImageId' --output text)
ID=$(aws ec2 run-instances --image-id $AMI --instance-type g4dn.xlarge --security-group-ids $SG \
      --instance-initiated-shutdown-behavior stop \
      --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=100,VolumeType=gp3}' \
      --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=corpusmr-demo-gpu}]' --query 'Instances[0].InstanceId' --output text)

# 3. A fixed address, so Lightsail always finds it.
ALLOC=$(aws ec2 allocate-address --query AllocationId --output text)
aws ec2 wait instance-running --instance-ids $ID
aws ec2 associate-address --instance-id $ID --allocation-id $ALLOC
aws ec2 describe-addresses --allocation-ids $ALLOC --query 'Addresses[0].PublicIp' --output text   # = GPU_IP

# 4. An IAM user that can only start this one instance (Lightsail cannot use an EC2 role).
ACCT=$(aws sts get-caller-identity --query Account --output text)
aws iam create-user --user-name corpusmr-demo-waker
aws iam put-user-policy --user-name corpusmr-demo-waker --policy-name start-gpu --policy-document "{\"Version\":\"2012-10-17\",\"Statement\":[
 {\"Effect\":\"Allow\",\"Action\":\"ec2:StartInstances\",\"Resource\":\"arn:aws:ec2:us-east-1:$ACCT:instance/$ID\"},
 {\"Effect\":\"Allow\",\"Action\":\"ec2:DescribeInstances\",\"Resource\":\"*\"}]}"
aws iam create-access-key --user-name corpusmr-demo-waker    # shown once; paste into setup.sh's prompts
echo "GPU_INSTANCE_ID=$ID"
```

Then on the GPU server: unpack the code bundle to /opt/corpusmr-gpu and run `sudo bash deploy/demo/gpu/setup_gpu.sh`.
On Lightsail: `sudo GPU_INSTANCE_ID=i-... GPU_IP=... bash /opt/corpusmr/deploy/demo/setup.sh`.

A G-instance vCPU quota of 4 allows one running g4dn.xlarge: another running T4 instance blocks the start (the demo
then stays on the CPU).
