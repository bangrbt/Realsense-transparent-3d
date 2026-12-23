"""Review revocations override a checkpoint's historical validation claim."""
import json
from pathlib import Path


def reject_revoked_checkpoint(path):
    path = Path(path)
    sidecar = path.with_suffix(path.suffix+'.revoked.json')
    if sidecar.is_file():
        notice = json.loads(sidecar.read_text(encoding='utf-8'))
        if notice.get('revoked') is not False:
            raise ValueError('Checkpoint bị thu hồi trạng thái validation: '+
                             notice.get('reason', 'Nguồn nhãn chưa được xác nhận.'))
