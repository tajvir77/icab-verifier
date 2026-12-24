# ICAB / ICMAB Certificate of Practice Verifier

AI-assisted verification of ICAB (CA) and ICMAB (CMA) Certificates of Practice.

## Overview
Checking hundreds of certificates by hand is slow and error-prone. This project reads scanned or photographed certificates, extracts the key information, compares it with reference data and reports the result for each file.

## How It Works
1. **Input:** Accepts PDF and image certificates, processed one by one or as a whole folder.
2. **Image preparation:** Corrects page rotation and slight tilt, then detects text lines.
3. **Text reading:** PaddleOCR-VL 1.6, a vision-language model, reads printed and handwritten text.
4. **Type detection:** Identifies whether a certificate is CA or CMA.
5. **Information extraction:** Pulls out the required fields using pattern-based rules.
6. **Verification:** Matches the fields against reference data using rule-based and fuzzy matching.
7. **Reporting:** Produces Excel and CSV reports with a detailed log.

## What Is Verified
| Certificate | Fields | Reference |
|---|---|---|
| CA | Enrolment number, name, firm, practice status | ICAB member records |
| CMA | Membership number, name, practice status, firm (if present) | List of Practising Firms |

## Results
- **YES, CORRECT:** the required fields match.
- **NO, INCORRECT:** one or more fields do not match.
- **NOT ENOUGH INFORMATION:** required information is missing, unreadable or not found.
- **API ERROR:** reference data could not be checked; retry later.

## Key Features
- Ignores titles such as Md., Mr. and Dr. when comparing names
- Resumes an interrupted batch without repeating finished files
- Copies flagged certificates into separate folders for manual review

## Built With
Python, PyTorch, Transformers, PaddleOCR-VL, RapidOCR, PyMuPDF, RapidFuzz, pandas, openpyxl

## Author
[Md. Tanvirul Islam](https://github.com/tajvir77)
