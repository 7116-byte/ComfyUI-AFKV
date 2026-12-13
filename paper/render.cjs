const {chromium}=require('playwright')
const {pathToFileURL}=require("node:url"), path=require("node:path")
;(async()=>{
 const browser=await chromium.launch({channel:'chrome',headless:true,args:['--disable-gpu','--disable-background-networking']})
 try{
 const page=await browser.newPage()
 const dir=__dirname
 await page.goto(pathToFileURL(path.join(dir,'AFKV.zh-CN.html')).href)
 await page.evaluate(()=>Promise.all(Array.from(document.images, img=>img.decode())))
 await page.emulateMedia({media:'print'})
 await page.evaluate(()=>document.fonts.ready)
 const gaps=await page.evaluate(()=>Array.from(document.querySelectorAll('section.page'),el=>Math.floor(el.querySelector('footer').getBoundingClientRect().top-el.querySelector('main').getBoundingClientRect().bottom)))
 console.log('content to footer gaps (pixels)',gaps)
 if(gaps.some(g=>g<0))console.warn('Page overflow')
 await page.pdf({path:path.join(dir,'AFKV.zh-CN.pdf'),preferCSSPageSize:true,printBackground:true,tagged:true,outline:true})
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
