const {chromium} = require('playwright')
const {pathToFileURL} = require('node:url')
const path = require('node:path')

async function render(browser, lang) {
  if (!['en', 'zh-CN'].includes(lang)) throw Error('Use en or zh-CN')
  const file = path.join(__dirname, 'AFKV.' + lang)
  const page = await browser.newPage()
  await page.goto(pathToFileURL(file + '.html').href)
  await page.evaluate(() => Promise.all(Array.from(document.images, image => image.decode())))
  await page.emulateMedia({media: 'print'})
  await page.evaluate(() => document.fonts.ready)
  const layout = await page.evaluate(() => Array.from(document.querySelectorAll('section.page'), section => {
    const main = section.querySelector('main')
    const footer = section.querySelector('footer')
    const gap = Math.floor(footer.getBoundingClientRect().top - main.getBoundingClientRect().bottom)
    const overflow = Math.max(0, main.scrollWidth - main.clientWidth)
    return {gap, overflow}
  }))
  console.log(lang, 'gaps', layout.map(row => row.gap), 'overflows', layout.map(row => row.overflow))
  if (layout.some(row => row.gap < 0 || row.overflow > 2)) throw Error('Page content exceeds margins')
  await page.pdf({path:file+'.pdf',preferCSSPageSize:true,printBackground:true,tagged:true,outline:true})
  await page.close()
}

;(async () => {
  const browser = await chromium.launch({channel:'chrome',headless:true,args:['--disable-gpu','--disable-background-networking']})
  try {
    for (const lang of process.argv.length > 2 ? process.argv.slice(2) : ['zh-CN', 'en']) {
      await render(browser, lang)
    }
  } finally { await browser.close() }
})().catch(e => { console.error(e); process.exitCode=1 })
