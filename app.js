(() => {
  document.querySelectorAll('[data-print]').forEach((button) => {
    button.addEventListener('click', () => window.print());
  });

  const bindCopy = (buttonSelector, contentSelector) => {
    const button = document.querySelector(buttonSelector);
    const content = document.querySelector(contentSelector);
    if (!button || !content) return;
    button.addEventListener('click', async () => {
      const value = content.textContent ?? '';
      try {
        await navigator.clipboard.writeText(value);
        button.textContent = 'Copied';
      } catch {
        const range = document.createRange();
        range.selectNodeContents(content);
        const selection = window.getSelection();
        selection.removeAllRanges();
        selection.addRange(range);
        button.textContent = 'Selected';
      }
      setTimeout(() => { button.textContent = 'Copy'; }, 1600);
    });
  };

  bindCopy('[data-copy-config]', '#config-code');
})();
