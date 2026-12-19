# AMI Dataset Download Guide

Official website: https://groups.inf.ed.ac.uk/ami/download/

## Team working subset (20 recordings)

Select these five scenario sessions:
- ES2004
- ES2014
- IS1009
- TS3003
- TS3007

For every selected session, check all four parts: a, b, c, d. This gives 20 recordings
(each part is roughly 15-40 minutes): ES2004a-d, ES2014a-d, IS1009a-d, TS3003a-d, TS3007a-d.

## Media stream selection

For the shared baseline, select:
- Headset mix

Do not select: RealMedia audio mix, Lapel mix, Individual lapels, Individual headsets, Microphone array, video streams,
Slides, Shared Docs, Pen files, Whiteboard files (not required for the speech-to-text baseline).

Download separately from the annotations section:
- AMI Manual Annotations v1.6.2 (required for reference annotations)
- AMI Automatic Annotations v1.5.1 (optional)

## Per-person data access

- Taqwa: owns the first download of the 20 Headset Mix files and Manual Annotations (`Taqwa/scripts/download_ami.py`).
- Farha: reuses Taqwa's audio files (shared Drive folder). Individual Headsets require team approval.
- Malak, Manna, Hend, Fatma, Dina: no raw audio download; use upstream outputs.

## Accuracy note

The selected 20-recording set is the team's chosen working subset, not the official AMI 16-meeting evaluation split.
Keep the IDs identical across the team's pipeline and reports.
