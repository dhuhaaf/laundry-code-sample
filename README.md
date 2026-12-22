# Local Garment Recognition (`localGarmentScan.ts`)

## Overview
Handles garment recognition directly in the browser without requiring an external API or backend. Analyzes clothing photos and care labels to identify garment colors, fabric types, and washing instructions.

## How It Works

1. **Color Detection:** Uses k-means clustering to identify the dominant color in a garment photo and match it to a predefined color palette.

2. **Fabric Recognition:** Extracts fabric composition from care label text using OCR. If no fabric information is found, estimates the fabric from the garment photo.

3. **Care Label Recognition:** Uses Tesseract.js to read written care instructions and a CNN model to recognize washing symbols.

4. **Instruction Parsing:** Extracts washing, bleaching, drying, ironing, and dry-cleaning instructions using keyword matching and regular expressions.

5. **Analysis Assembly:** Combines all results into a `GarmentAnalysis` object, assigns a confidence level, and generates laundry tips.

## Dependencies
- `garmentScan.ts`: Defines the analysis output structure.
- `localFabricGuess.ts`: Estimates fabric types from photos.
- `localCareSymbols.ts`: Recognizes care symbols.
- `tesseract.js`: Extracts text from clothing labels.

## Main Function

`analyzeGarmentLocally(photo, labelPhoto, onProgress)`

Coordinates the recognition process and returns a `GarmentAnalysis` containing the garment's color, fabric, care instructions, and laundry tips.
