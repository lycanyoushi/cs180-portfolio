// Let the contents navigation announce the current experiment to screen readers.
document.addEventListener('DOMContentLoaded', () => {
  const range = document.getElementById('hybrid-width');
  if (range) {
    const canvas = document.querySelector('.hybrid-canvas');
    const output = document.getElementById('hybrid-width-value');
    const update = () => {
      canvas.style.setProperty('--hybrid-width', range.value + 'px');
      output.value = range.value + ' px';
    };
    const resize = () => {
      range.max = Math.min(480, Math.floor(canvas.clientWidth - 32));
      range.value = Math.min(Number(range.value), Number(range.max));
      update();
    };
    range.addEventListener('input', update);
    window.addEventListener('resize', resize);
    resize();
  }
  const links = Array.from(document.querySelectorAll('.contents-link'));
  if (!('IntersectionObserver' in window)) return;
  const observer = new IntersectionObserver(entries => {
    const active = entries.find(entry => entry.isIntersecting);
    if (!active) return;
    links.forEach(link => {
      if (link.hash === '#' + active.target.id) link.setAttribute('aria-current', 'location');
      else link.removeAttribute('aria-current');
    });
  }, { rootMargin: '-15% 0px -65% 0px', threshold: 0 });
  document.querySelectorAll('.report-section').forEach(section => observer.observe(section));
});
