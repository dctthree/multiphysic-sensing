# Multimodal Continual Memory Lab

This is an interactive demo for showcasing explainability, continual learning, and multimodal memory mechanisms. Through a deterministic synthetic data stream, the project simulates how images, waveform signals, and point clouds can be organized into an "event memory" and demonstrates key phenomena in continual learning:

- Sparse writing into long-term memory
- Single-modality cues triggering cross-modal event reconstruction
- Memory-capacity-constrained forgetting, merging, and prototyping
- Comparison between ordinary sequential learning and replay-assisted continual learning

## Project Focus

The goal of this demo is to illustrate how memory can be selectively stored, retrieved, and forgotten in multimodal continual learning, rather than directly serving as an industrial-grade recognition system. The current version uses deterministic synthetic data, metrics, and visualizations, making it suitable for paper presentations, product demos, technical discussions, and portfolio showcases.

## Key Highlights

- Visualizes multimodal event streams and the evolution of event memory
- Supports single-modality cues for full-event memory retrieval
- Provides adjustable parameters: wake-up threshold, capacity, Top-K, and speed
- Includes a default test flow and result comparison table for rapid demonstration

## Tech Stack

- Frontend: Next.js + TypeScript + Vite
- Interaction and UI: React-based visualization interface
- Runtime: Node.js 22.13+ and npm

## Local Run

```bash
cd source
npm ci
npm run dev
```

Then open the local address in your browser:

```text
http://localhost:5173/
```

## Build and Test

```bash
cd source
npm run build
npm test
```

## Project Structure

- source/: frontend source code and interaction logic
- README_TEST.md: test instructions and default experiment results
- PACKAGE_CONTENTS.txt: delivery checklist
- Multimodal Continual Memory Lab Technical Manual and Test Handbook.docx: technical documentation

## Portfolio / Resume Showcase Description

Multimodal Continual Memory Lab is an interactive demo for explainable continual learning. It uses a synthetic event stream to show how images, waveforms, and point clouds can be encoded and organized into cross-modal event memories, and demonstrates memory sparsification, retrieval, forgetting, and merging behaviors. The project is well suited for presenting multimodal memory systems, retrieval mechanisms, explainable AI, and continual learning prototype design capabilities.

## Short Social Media / Project Intro

A continual learning demo centered on multimodal event memory, showing how sparse memory mechanisms enable cross-modal retrieval and forgetting comparison. Suitable for algorithm demos, research presentations, and portfolio introductions.

## Notes

The current version focuses on mechanism-level demonstration and interaction design. Its data and results are based on deterministic synthetic logic and are intended for display and technical communication rather than representing real-world recognition performance.
