#!/bin/bash
set -e
NAME=$1; GPU=$2; shift 2
[ -z "$NAME" ] || [ -z "$1" ] && { sed -n '2,15p' "$0"; exit 1; }
case $GPU in
  full) RES="nvidia.com/gpu: 1" ;;
  mig)  RES="nvidia.com/mig-1g.12gb: 1" ;;
  *) echo "gpu must be 'full' or 'mig'"; exit 1 ;;
esac
CMD="$*"
LOGDIR=${LOG_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/logs}
SHM_MNT=""; SHM_VOL=""
if [ -n "$SHM" ]; then
  SHM_MNT="          volumeMounts:
            - name: dshm
              mountPath: /dev/shm"
  SHM_VOL="      volumes:
        - name: dshm
          emptyDir:
            medium: Memory
            sizeLimit: $SHM"
fi
LIFE=""; [ -n "$LIFETIME" ] && LIFE="        lifetime: \"$LIFETIME\""

kubectl create -f - <<EOF
apiVersion: batch/v1
kind: Job
metadata:
  generateName: ${NAME}-
  namespace: ${NAMESPACE:-apetrovy}
spec:
  backoffLimit: 0
  ttlSecondsAfterFinished: 604800
  template:
    metadata:
      labels:
        home: eos
        mount-afs: "true"
        mount-cvmfs: "true"
        mount-eos: "true"
${LIFE}
    spec:
      restartPolicy: Never
      containers:
        - name: container
          image: registry.cern.ch/ngt/lxplus-like:9
          command: ["/usr/bin/tini", "--", "/bin/bash", "-lc"]
          args:
            - |
              set -o pipefail
              mkdir -p ${LOGDIR}
              ${CMD} 2>&1 | tee ${LOGDIR}/${NAME}.\$(hostname).log
          resources:
            limits:
              ${RES}
${SHM_MNT}
${SHM_VOL}
      nodeSelector:
        nvidia.com/gpu.product: NVIDIA-H100-NVL
EOF
