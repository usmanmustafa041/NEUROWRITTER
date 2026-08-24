(() => {
  const canvas = document.getElementById("particle-field");
  if (!canvas) return;
  const context = canvas.getContext("2d");
  let particles = [];
  let width = 0;
  let height = 0;
  let pointer = { x: -1000, y: -1000 };

  function resize() {
    const scale = Math.min(window.devicePixelRatio || 1, 2);
    width = window.innerWidth;
    height = window.innerHeight;
    canvas.width = width * scale;
    canvas.height = height * scale;
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;
    context.setTransform(scale, 0, 0, scale, 0, 0);
    const count = Math.min(220, Math.max(90, Math.round((width * height) / 8500)));
    particles = Array.from({ length: count }, () => ({
      x: Math.random() * width,
      y: Math.random() * height,
      z: Math.random() * 0.9 + 0.15,
      vx: (Math.random() - 0.5) * 0.34,
      vy: (Math.random() - 0.5) * 0.34,
      hue: Math.random() > 0.64 ? 265 : 190,
    }));
  }

  function draw() {
    context.clearRect(0, 0, width, height);
    for (let i = 0; i < particles.length; i += 1) {
      const p = particles[i];
      p.x += p.vx * p.z;
      p.y += p.vy * p.z;
      if (p.x < -20) p.x = width + 20;
      if (p.x > width + 20) p.x = -20;
      if (p.y < -20) p.y = height + 20;
      if (p.y > height + 20) p.y = -20;
      const distance = Math.hypot(p.x - pointer.x, p.y - pointer.y);
      const pull = distance < 160 ? (160 - distance) / 160 : 0;
      const radius = 1.1 + p.z * 2.2 + pull * 1.2;
      context.beginPath();
      context.fillStyle = `hsla(${p.hue}, 100%, 78%, ${0.25 + p.z * 0.45})`;
      context.shadowBlur = 14 * p.z;
      context.shadowColor = `hsla(${p.hue}, 100%, 68%, .8)`;
      context.arc(p.x, p.y, radius, 0, Math.PI * 2);
      context.fill();
      for (let j = i + 1; j < particles.length; j += 1) {
        const q = particles[j];
        const dx = p.x - q.x;
        const dy = p.y - q.y;
        const gap = Math.hypot(dx, dy);
        if (gap < 95) {
          context.beginPath();
          context.strokeStyle = `hsla(${p.hue}, 100%, 76%, ${(1 - gap / 95) * 0.16})`;
          context.lineWidth = 0.55;
          context.moveTo(p.x, p.y);
          context.lineTo(q.x, q.y);
          context.stroke();
        }
      }
    }
    context.shadowBlur = 0;
  }

  function animate() {
    draw();
    requestAnimationFrame(animate);
  }
  window.addEventListener("resize", resize);
  window.addEventListener("pointermove", (event) => { pointer = { x: event.clientX, y: event.clientY }; }, { passive: true });
  resize();
  animate();
})();
