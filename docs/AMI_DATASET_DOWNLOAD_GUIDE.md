# AMI Dataset Download Guide

Official website: https://groups.inf.ed.ac.uk/ami/download/

## Team working subset (20 recordings)

Select these five scenario sessions:
- ES2004
- ES2014
- IS1009
- TS3003
- TS3007

For every selected session, check all four parts: a, b, c, d.

This gives 20 one-hour recordings:
ES2004a-d, ES2014a-d, IS1009a-d, TS3003a-d, TS3007a-d.

## Media stream selection

For the shared baseline, select:
- Headset mix

Do not select:
- RealMedia audio mix
- Lapel mix
- Individual lapels
- Individual headsets
- Microphone array
- Video streams
- Slides, Shared Docs, Pen files, Whiteboard files (not required for the current Member 1 ASR baseline)

Download separately from the annotations section:
- AMI Manual Annotations v1.6.2 (required for reference annotations)
- AMI Automatic Annotations v1.5.1 (optional for this pipeline)

## Per-member data access

- Taqwa: owns the first download of the 20 Headset Mix files and Manual Annotations.
- Farha: reuses Taqwa's same audio files. Download a duplicate only if she cannot access the shared dataset. Individual Headsets are not part of the baseline and require team approval.
- Malak, Manna, Hend, Fatma, Dina: no direct raw audio download required; use upstream outputs.

## Accuracy note

The selected 20-recording set is the team's chosen working subset. It is not the official AMI 16-meeting evaluation split. Keep the IDs identical across the team's pipeline and reports.
