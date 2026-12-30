// Turns a drawing into a 28x28 tensor in the same style as MNIST:
// the digit is fitted into a 20x20 box and then centred by its centre of mass.
// The input pixels are grayscale 0..255, white digit on black background.

const SIZE = 28;
const BOX = 20;

function sampleBilinear(pixels, width, height, x, y) {
  if (x < 0 || y < 0 || x > width - 1 || y > height - 1) return 0;
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  const x1 = Math.min(width - 1, x0 + 1);
  const y1 = Math.min(height - 1, y0 + 1);
  const fx = x - x0;
  const fy = y - y0;

  const v00 = pixels[y0 * width + x0];
  const v10 = pixels[y0 * width + x1];
  const v01 = pixels[y1 * width + x0];
  const v11 = pixels[y1 * width + x1];

  return (v00 * (1 - fx) + v10 * fx) * (1 - fy) + (v01 * (1 - fx) + v11 * fx) * fy;
}

function centerByMass(image) {
  let total = 0;
  let sumX = 0;
  let sumY = 0;

  for (let r = 0; r < SIZE; r++) {
    for (let c = 0; c < SIZE; c++) {
      const v = image[r * SIZE + c];
      if (v > 0) {
        total += v;
        sumX += v * (c + 0.5);
        sumY += v * (r + 0.5);
      }
    }
  }
  if (total === 0) return image;

  const shiftX = SIZE / 2 - sumX / total;
  const shiftY = SIZE / 2 - sumY / total;

  const out = new Float32Array(SIZE * SIZE);
  for (let r = 0; r < SIZE; r++) {
    for (let c = 0; c < SIZE; c++) {
      const srcX = c - shiftX;
      const srcY = r - shiftY;
      const v = sampleBilinear(image, SIZE, SIZE, srcX, srcY);
      out[r * SIZE + c] = v > 0 ? (v > 1 ? 1 : v) : 0;
    }
  }
  return out;
}

export function toMnistInput(pixels, width, height) {
  const threshold = 30;

  // Bounding box of the ink
  let minX = width;
  let minY = height;
  let maxX = -1;
  let maxY = -1;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (pixels[y * width + x] > threshold) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }
  if (maxX < 0) return null;

  const boxW = maxX - minX + 1;
  const boxH = maxY - minY + 1;

  // Fit the longer side of the drawing into a 20x20 box
  const scale = BOX / Math.max(boxW, boxH);
  const scaledW = boxW * scale;
  const scaledH = boxH * scale;
  const offsetX = (SIZE - scaledW) / 2;
  const offsetY = (SIZE - scaledH) / 2;

  const raw = new Float32Array(SIZE * SIZE);
  const sub = [0.25, 0.75]; // 2x2 samples per output pixel

  for (let r = 0; r < SIZE; r++) {
    for (let c = 0; c < SIZE; c++) {
      let value = 0;
      for (let sy = 0; sy < 2; sy++) {
        for (let sx = 0; sx < 2; sx++) {
          // Position inside the scaled drawing, mapped back to source pixels
          const u = (c + sub[sx] - offsetX) / scale;
          const v = (r + sub[sy] - offsetY) / scale;
          const px = minX - 0.5 + u;
          const py = minY - 0.5 + v;
          value += sampleBilinear(pixels, width, height, px, py) / 255;
        }
      }
      raw[r * SIZE + c] = value / 4;
    }
  }

  return centerByMass(raw);
}
