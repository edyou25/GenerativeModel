---
marp: true
title: DDPM vs Flow Matching
description: Minimal 5-minute overview
paginate: true
theme: default
style: |
  :root {
    --bg: #f7f4ee;
    --ink: #1c1b1a;
    --muted: #6d675f;
    --ddpm: #2d6a4f;
    --flow: #0b4f6c;
    --card: #fffdf8;
  }
  section {
    font-family: "Avenir Next", "Helvetica Neue", "Segoe UI", sans-serif;
    background:
      radial-gradient(circle at 15% 18%, #ffffff 0%, transparent 38%),
      radial-gradient(circle at 88% 82%, #efe9de 0%, transparent 45%),
      var(--bg);
    color: var(--ink);
    padding: 56px 64px;
    line-height: 1.35;
    font-size: 30px;
  }
  h1, h2, h3 { margin: 0 0 14px 0; letter-spacing: 0.3px; }
  h1 { font-size: 56px; }
  h2 { font-size: 44px; }
  p, li { font-size: 28px; margin: 8px 0; }
  ul { margin: 8px 0 0 24px; }
  strong { color: #111; }
  .small { font-size: 22px; color: var(--muted); }
  .tag-ddpm { color: var(--ddpm); font-weight: 700; }
  .tag-flow { color: var(--flow); font-weight: 700; }
  .card {
    background: var(--card);
    border: 1.5px solid #e6dfd2;
    border-radius: 16px;
    padding: 16px 22px;
    margin-top: 10px;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    margin-top: 14px;
    font-size: 24px;
    background: var(--card);
    border-radius: 14px;
    overflow: hidden;
  }
  th, td {
    border: 1px solid #e6dfd2;
    padding: 10px 12px;
    text-align: left;
  }
  th { background: #f3eee3; }
---

# DDPM vs Flow Matching
## Group Meeting

- Core question: how do we generate high-quality samples from noise?
- Goal: understand two mainstream paradigms and their trade-offs

<div class="small">Mon Mar 9 2026</div>

---

## Shared Framing First

- Both learn a mapping from a simple distribution to data distribution
- Both are used in image, video, audio, and molecule generation
- Main differences:
  - how the path is defined
  - how the objective is formulated
  - sampling speed vs stability

---

## DDPM: Core Idea

<div class="card">

- Forward process: gradually add noise  
  $x_t = \sqrt{\bar{\alpha}_t}x_0 + \sqrt{1-\bar{\alpha}_t}\,\epsilon$
- Reverse process: learn denoising (predict noise or score)
- Common training target: MSE on $\epsilon$

</div>

- Intuition: break hard generation into many easy restoration steps

---

## DDPM: Canonical Papers & Uses

- Canonical papers:
  - Ho et al., 2020, *Denoising Diffusion Probabilistic Models*
  - Nichol & Dhariwal, 2021, *Improved DDPM*
  - Rombach et al., 2022, *Latent Diffusion Models*
- Typical applications:
  - text-to-image (Stable Diffusion family)
  - inpainting, super-resolution, controllable editing

<div class="small">Pros: high quality, stable training. Cons: many sampling steps, slower inference.</div>

---

## Flow Matching: Core Idea

<div class="card">

- Define a continuous flow $x_t$, and learn velocity field $v_\theta(x,t)$
- ODE dynamics: $\frac{dx}{dt}=v_\theta(x,t)$
- Training: match the target velocity along the path (flow matching loss)

</div>

- Intuition: learn one continuous transport path, not a long discrete denoising chain

---

## Flow Matching: Canonical Papers & Uses

- Canonical papers:
  - Lipman et al., 2023, *Flow Matching for Generative Modeling*
  - Albergo & Vanden-Eijnden, 2023, *Stochastic Interpolants*
  - Esser et al., 2024, *Scaling Rectified Flow Transformers*
- Typical applications:
  - high-resolution image generation
  - video generation and large-scale multimodal generation

<div class="small">Pros: often faster sampling, flexible path design. Cons: more sensitive training details.</div>

---

## Trade-offs

<iframe width="560" height="315" src="https://www.youtube.com/embed/firXjwZ_6KI?si=-F_WVPb3F7_7cuwy&amp;start=905" title="YouTube video player" frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen></iframe>

---

## Control Barrier Fuctions IROS 2026

<iframe width="560" height="315" src="https://www.youtube.com/embed/57qgoe7YJao?si=F84j_EVyQcMLn2EM&amp;start=86" title="YouTube video player" frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen></iframe>

## Neural Control Barrier Fuctions IROS 2024

<iframe width="560" height="315" src="https://www.youtube.com/embed/1id0C6jiFEg?si=E6J2zrW_LNVt4JUI&amp;start=9" title="YouTube video player" frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen></iframe>

