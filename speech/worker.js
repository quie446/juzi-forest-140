// Speech is processed inside this worker. Only static model resources are fetched.
import init from './asr-B3QtWJoU.js';
import {createOnlineRecognizer,OnlineRecognizerTypes} from './index.js';

let recognizer,stream,last='',completed=0,rate;
async function part(name){
  const url=new URL(name+'.bin',import.meta.url);
  let cache;
  try{cache=await caches.open('sentence-forest-zh-14m-v1')}catch{}
  for(let attempt=0;attempt<2;attempt++){
    try{
      const hit=attempt===0&&await cache?.match(url);
      const response=hit||await fetch(url,{cache:attempt?'reload':'default'});
      if(!response.ok)throw Error('download');
      const bytes=await response.arrayBuffer();
      const unpacked=await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
      if(!hit&&cache)try{await cache.put(url,new Response(bytes))}catch{}
      postMessage({progress:++completed});
      return unpacked;
    }catch(error){if(attempt)throw error}
  }
}
async function prepare(){
  const [wasm,tokens,decoder,joiner,...blocks]=await Promise.all([
    'runtime0','tokens0','decoder0','joiner0','encoder0','encoder1','encoder2','encoder3','encoder4','encoder5'
  ].map(part));
  const mod=await init({wasmBinary:new Uint8Array(wasm)});
  const encoder=await new Blob(blocks).arrayBuffer();
  const vocabulary='一会儿 小鸟 小狗 小兔子 金鱼 吐泡泡 摆尾巴 吃草 大雁 唱歌 绵羊 白云 雪地 蝴蝶 花朵 蜜蜂 树枝 小马 玩球 影子 月亮 雨点儿 山坡 小猴子 小朋友 荷叶 秋天 小船 星星 青蛙 桃花 小草 草地'.split(' ');
  const files={'tokens.txt':tokens,'encoder.onnx':encoder,'decoder.onnx':decoder,'joiner.onnx':joiner,
    'words.txt':new TextEncoder().encode(vocabulary.join('\n')+'\n')};
  for(const [name,data] of Object.entries(files))mod.FS_createDataFile('/',name,new Uint8Array(data),true,false,true);
  recognizer=createOnlineRecognizer(mod,{type:OnlineRecognizerTypes.Transducer,modelConfig:{debug:0},
    decodingMethod:'modified_beam_search',maxActivePaths:6,hotwordsFile:'./words.txt',hotwordsScore:1.35});
  for(const name of Object.keys(files))mod.FS_unlink('/'+name);
  postMessage({ready:true});
}
function reset(){
  stream?.free();stream=null;last='';
}
onmessage=({data})=>{
  try{
    if(data.begin){reset();rate=data.rate;stream=recognizer.createStream();return}
    if(data.cancel){reset();return}
    if(!stream)return;
    if(data.samples)stream.acceptWaveform(rate,data.samples);
    if(data.finish){
      stream.acceptWaveform(rate,new Float32Array(rate));
      stream.inputFinished();
    }
    let decoded=false;
    while(recognizer.isReady(stream)){recognizer.decode(stream);decoded=true}
    if(!decoded&&!data.finish)return;
    const text=recognizer.getResult(stream).text.trim();
    if(data.finish||text!==last)postMessage({id:data.id,text,final:!!data.finish});
    last=text;
    if(data.finish)reset();
  }catch{postMessage({failed:true})}
};
prepare().catch(()=>postMessage({failed:true}));
