(() => {
  const revealNodes = document.querySelectorAll('[data-reveal]');
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  if (reducedMotion || !('IntersectionObserver' in window)) {
    revealNodes.forEach((node) => node.classList.add('visible'));
  } else {
    const observer = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          entry.target.classList.add('visible');
          observer.unobserve(entry.target);
        }
      });
    }, { threshold: 0.12, rootMargin: '0px 0px -40px' });
    revealNodes.forEach((node) => observer.observe(node));
  }

  document.querySelectorAll('[data-print]').forEach((button) => {
    button.addEventListener('click', () => window.print());
  });

  const copyButton = document.querySelector('[data-copy-citation]');
  if (copyButton) {
    copyButton.addEventListener('click', async () => {
      const citation = document.querySelector('#citation-code')?.textContent ?? '';
      try {
        await navigator.clipboard.writeText(citation);
        copyButton.textContent = 'Copied';
        setTimeout(() => { copyButton.textContent = 'Copy'; }, 1600);
      } catch {
        const selection = window.getSelection();
        const range = document.createRange();
        range.selectNodeContents(document.querySelector('#citation-code'));
        selection.removeAllRanges();
        selection.addRange(range);
        copyButton.textContent = 'Selected';
      }
    });
  }
})();
