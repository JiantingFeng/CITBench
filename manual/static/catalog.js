document.addEventListener('DOMContentLoaded', () => {
  const field = document.querySelector('#filter')
  if (!field) return
  const group = document.querySelector('#group')
  const cards = [...document.querySelectorAll('a[data-group]')]
  const update = () => {
    const words = field.value.trim().toLowerCase().split(/\s+/)
    let n = 0
    for (const card of cards) {
      const text = card.textContent.toLowerCase()
      card.hidden = (group.value && card.dataset.group !== group.value) ||
        words.some(word => !text.includes(word))
      if (!card.hidden) n++
    }
    document.querySelector('#total').textContent = n + ' / ' + cards.length
    document.querySelector('#empty').hidden = n > 0
  }
  field.addEventListener('input', update)
  group.addEventListener('change', update)
  update()
})

// File URLs have opaque origins. Only pass the active display mode.
document.addEventListener('DOMContentLoaded', () => {
  const chart = document.querySelector('iframe.explorer')
  if (!chart) return
  const system = matchMedia('(prefers-color-scheme: dark)')
  const update = () => {
    const mode = document.body.dataset.theme
    const citbenchDark = mode === 'dark' || (mode !== 'light' && system.matches)
    chart.contentWindow?.postMessage({citbenchDark}, '*')
  }
  new MutationObserver(update).observe(document.body, {attributes:true, attributeFilter:['data-theme']})
  chart.addEventListener('load', update)
  system.addEventListener('change', update)
  update()
})

// Use the embedded record on file://, where fetching a sibling .bib can fail.
document.addEventListener('DOMContentLoaded', () => {
  for (const link of document.querySelectorAll('a.bib-download[data-bibtex]')) {
    const button = document.createElement('button')
    button.type = 'button'
    button.className = 'bib-copy'
    button.title = 'Copy BibTeX'
    button.setAttribute('aria-label', 'Copy BibTeX for ' +
      link.closest('.bib-entry').querySelector('.bib-title').textContent)
    button.innerHTML = '<svg aria-hidden="true" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><rect x="8" y="8" width="13" height="13" rx="2"/><path d="M16 5V4a2 2 0 0 0-2-2H4a2 2 0 0 0-2 2v10a2 2 0 0 0 2 2h1"/></svg>'
    const status = document.createElement('span')
    status.className = 'bib-status'
    status.setAttribute('role', 'status')
    link.hidden = true
    link.after(button, status)
    let timer
    button.addEventListener('click', async () => {
      clearTimeout(timer)
      try {
        await navigator.clipboard.writeText(link.dataset.bibtex)
        status.textContent = 'Copied'
      } catch {
        link.hidden = false
        link.click()
        status.textContent = 'Download BibTeX'
      }
      timer = setTimeout(() => { status.textContent = '' }, 1800)
    })
  }
})
