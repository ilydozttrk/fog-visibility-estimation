// Build the SLR Word document. Run: NODE_PATH=<dir with docx> node build_docx.js <out.docx>
const fs = require("fs");
const path = require("path");
const D = require("docx");
const { Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, Table, TableRow, TableCell, WidthType, BorderStyle,
  ShadingType, PageOrientation, Footer, PageNumber, TableOfContents, ImageRun, PageBreak, LevelFormat, SequentialIdentifier, VerticalAlign } = D;

const HERE = __dirname;
const A = require("./content_a.js");
const B = require("./content_b.js");
const bib = JSON.parse(fs.readFileSync(path.join(HERE, "bib.json"), "utf8"));
const ex = JSON.parse(fs.readFileSync(path.join(HERE, "extraction.json"), "utf8"));
const slog = JSON.parse(fs.readFileSync(path.join(HERE, "search_log.json"), "utf8"));
const sel = JSON.parse(fs.readFileSync(path.join(HERE, "selection.json"), "utf8"));
const snow = JSON.parse(fs.readFileSync(path.join(HERE, "snowball.json"), "utf8"));
const FONT = "Times New Roman";
const PORTRAIT_W = 8788; // 21 cm - 3 cm - 2.5 cm in DXA
const LAND_W = 13721;    // 29.7 cm - 3 cm - 2.5 cm

// ---------- citations ----------
const order = []; const num = {};
function cite(key) {
  if (!bib[key]) throw new Error("Unknown citation key: " + key);
  if (!(key in num)) { order.push(key); num[key] = order.length; }
  return num[key];
}
function citeText(keys) {
  const ns = [...new Set(keys.map(cite))].sort((a, b) => a - b);
  const parts = []; let i = 0;
  while (i < ns.length) {
    let j = i; while (j + 1 < ns.length && ns[j + 1] === ns[j] + 1) j++;
    if (j - i >= 2) parts.push(`[${ns[i]}]–[${ns[j]}]`); else for (let k = i; k <= j; k++) parts.push(`[${ns[k]}]`);
    i = j + 1;
  }
  return parts.join(", ");
}
// parse inline markup -> TextRun[]; also resolves citations
function runs(text, opt = {}) {
  const out = [];
  const re = /\[@([^\]]+)\]|\*\*(.+?)\*\*|_(.+?)_/g; let last = 0, m;
  const size = opt.size; const base = { font: FONT, size, color: "000000", bold: opt.bold, italics: opt.italics };
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ ...base, text: text.slice(last, m.index) }));
    if (m[1]) out.push(new TextRun({ ...base, text: citeText(m[1].split(";").map(s => s.trim().replace(/^@/, ""))) }));
    else if (m[2]) out.push(new TextRun({ ...base, text: m[2], bold: true }));
    else if (m[3]) out.push(new TextRun({ ...base, text: m[3], italics: true }));
    last = re.lastIndex;
  }
  if (last < text.length) out.push(new TextRun({ ...base, text: text.slice(last) }));
  return out;
}
const P = (text, o = {}) => new Paragraph({ children: runs(text, o), alignment: o.align ?? AlignmentType.JUSTIFIED,
  indent: o.noIndent ? undefined : { firstLine: 709 }, spacing: { line: o.line ?? 360, after: o.after ?? 120, before: o.before ?? 0 }, keepNext: o.keepNext });
const H = (text, level) => new Paragraph({ heading: level, children: [new TextRun({ text, font: FONT })] });
const bullet = (text) => new Paragraph({ children: runs(text), numbering: { reference: "bul", level: 0 }, alignment: AlignmentType.JUSTIFIED, spacing: { line: 360, after: 80 } });

// ---------- tables ----------
const border = { style: BorderStyle.SINGLE, size: 4, color: "808080" };
const borders = { top: border, bottom: border, left: border, right: border };
let tableNo = 0, figNo = 0;
function caption(kind, text) {
  if (kind === "Tablo") tableNo++; else figNo++;
  return new Paragraph({ alignment: AlignmentType.LEFT, keepNext: kind === "Tablo", spacing: { before: kind === "Tablo" ? 160 : 60, after: kind === "Tablo" ? 80 : 200, line: 276 },
    children: [new TextRun({ text: kind + " ", font: FONT, size: 22, bold: true }), new SequentialIdentifier(kind), new TextRun({ text: ". ", font: FONT, size: 22, bold: true }), ...runs(text, { size: 22 })] });
}
function table(headers, rows, widths, opt = {}) {
  const total = widths.reduce((a, b) => a + b, 0);
  const sz = opt.size ?? 20;
  const cell = (t, w, head) => new TableCell({ width: { size: w, type: WidthType.DXA }, borders, verticalAlign: VerticalAlign.TOP,
    shading: head ? { fill: "E7E6E6", type: ShadingType.CLEAR, color: "auto" } : undefined, margins: { top: 50, bottom: 50, left: 80, right: 80 },
    children: String(t).split("\n").map(line => new Paragraph({ alignment: AlignmentType.LEFT, spacing: { line: 240, after: 0 }, children: runs(line, { size: sz, bold: head }) })) });
  return new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: widths,
    rows: [new TableRow({ tableHeader: true, cantSplit: true, children: headers.map((h, i) => cell(h, widths[i], true)) }),
      ...rows.map(r => new TableRow({ cantSplit: opt.cantSplit ?? true, children: r.map((c, i) => cell(c, widths[i], false)) }))] });
}
const spacer = () => new Paragraph({ spacing: { after: 120 }, children: [] });

// table builders referenced from content
const S = Object.keys(ex).filter(k => k !== "_fields");
const themeName = { review: "Derlemeler", physics: "Fizik tabanlı / ölçüm temelleri", "dataset-synthetic": "Sentetik veri seti kaynakları", "early-dl": "Erken derin öğrenme ve hibrit ağlar",
  transfer: "Transfer öğrenme (öznitelik çıkarma/ince ayar)", regression: "Sıralı, dağılımsal ve hiyerarşik regresyon", fusion: "Fizik bilgili ve çok öznitelikli modeller", attention: "Dikkat mekanizmaları",
  multimodal: "Çok kipli ve zamansal modeller", synthetic: "Sentetik veri üretimi", "dataset-real": "Gerçek veri seti ve kıyaslama", night: "Gece ve düşük ışık" };
const TABLES = {
  rq: () => [caption("Tablo", "Araştırma soruları"), table(["Kod", "Araştırma sorusu", "Gerekçe ve yanıtlandığı bölüm"], [
    ["RQ1", "Görüntü tabanlı görüş tahmininde hangi derin öğrenme görev formülasyonları ve yaklaşımları kullanılmaktadır ve zaman içinde nasıl evrilmiştir?", "Alanın yöntemsel haritası; Bölüm 5.3, 5.4"],
    ["RQ2", "ImageNet ön eğitimli transfer öğrenme (VGG, ResNet vb.) nasıl kullanılmakta ve mimariler/stratejiler arasında hangi karşılaştırmalı kanıt bulunmaktadır?", "Projenin temel yöntemi; Bölüm 5.2"],
    ["RQ3", "Dikkat mekanizmaları (SE, CBAM, CA, Transformer) görüş tahminine nasıl eklenmekte ve katkıları nasıl doğrulanmaktadır?", "Genişletilmiş çalışmanın dikkat karşılaştırması; Bölüm 5.5"],
    ["RQ4", "Hangi gerçek ve sentetik veri setleri kullanılmakta; sentetikten gerçeğe aktarım ve veri setleri arası genelleme ne ölçüde sınanmaktadır?", "Projenin sentetik → gerçek tasarımı; Bölüm 5.1, 5.7"],
    ["RQ5", "Değerlendirme protokolleri (bölme, metrikler, belirsizlik, dış test, açıklanabilirlik) ne kadar güvenilir ve karşılaştırılabilirdir?", "Projenin ön kayıtlı değerlendirme tasarımı; Bölüm 5.8, 6"],
    ["RQ6", "Belirlenen boşluklar karşısında TÜBİTAK 2209-A projesi literatürde nerede konumlanmaktadır?", "Konumlandırma; Bölüm 7, 8"],
  ], [700, 4900, 3188])],
  search: () => [caption("Tablo", "Arama stratejisi ve sonuçları (arama tarihi 12.12.2026; tüm sorgular başlık ve özet alanında, 2010–2026)"),
    table(["ID", "Veri tabanı", "Sorgu", "Filtre", "Dönen kayıt", "Dahil edilen*"], slog.map(l => [l.id, l.database.replace(" (title_and_abstract.search)", "\n(başlık+özet)").replace(" (bulk search, title+abstract)", "\n(toplu arama)").replace(" (all fields)", "\n(tüm alanlar)"),
      l.query, l.filters.replace("publication_year:", "yıl ").replace("year:", "yıl ").replace("max_results 300", "en çok 300; ≥2010 sonradan"), String(l.hits), String(l.included)]),
      [650, 1350, 4000, 1150, 820, 818], { size: 18 }),
    P("* Dahil edilen: o sorgunun sonuçlarında yer alan ve sonunda dahil edilen veri tabanı kaynaklı çalışma sayısı; bir çalışma birden çok sorguda bulunabildiği için toplam 45'i aşar. Sınırlılıklar: OpenAlex ücretsiz kullanımda günlük kota ile sınırlıdır; Semantic Scholar toplu araması alan kısıtlamasını kendisi uygular; arXiv sorgusu tüm alanlarda aradığı için 2010 öncesi kayıtlar sonradan çıkarılmıştır. Türkçe sorgu (S7) yalnızca OpenAlex'te çalıştırılmıştır.", { size: 20, noIndent: true, line: 276 })],
  criteria: () => [caption("Tablo", "Dahil etme (IC) ve dışlama (EC) ölçütleri"), table(["Kod", "Ölçüt", "Gerekçe"], [
    ["IC1", "Kamera görüntüsünden ya da videodan atmosferik görüş mesafesini veya görüş seviyesini tahmin eden çalışma", "Taramanın odak görevi"],
    ["IC2", "Öğrenme tabanlı (derin öğrenme, transfer öğrenme ya da makine öğrenmesi) yöntem; ya da projenin kuramsal çerçevesi için gerekli fiziksel yöntem, veri seti veya ölçüm çalışması", "Hem yöntemsel odak hem kuramsal temel"],
    ["IC3", "Hakemli dergi, konferans bildirisi, kitap bölümü ya da açıkça ön baskı olarak etiketlenen çalışma", "Kanıt düzeyinin izlenebilmesi"],
    ["IC4", "2010–2026 arası yayın; daha eski temel çalışmalar yalnızca kartopu ile", "Son 15 yıla odak, temel kaynaklara erişim"],
    ["IC5", "İngilizce ya da Türkçe tam metin", "Tek gözden geçiricinin okuyabildiği diller"],
    ["EC1", "Öğrenme içermeyen klasik görüntü işleme (temel çalışma değilse)", "Kapsam derin öğrenme odaklı"],
    ["EC2", "Görüntü dışı veri (yalnızca meteorolojik zaman serisi, uydu, lidar, sensör) ya da ileriye dönük görüş tahmini", "Görev farklı"],
    ["EC3", "Özeti bulunmayan ya da yöntemi özetten anlaşılamayan kayıt", "Başlıktan çıkarım yapılmaz"],
    ["EC4", "Farklı görev: sis giderme, nesne algılama, sürüş riski, İHA görevleri, VLM sağlamlığı", "Görev farklı"],
    ["EC5", "Tam metni İngilizce ya da Türkçe olmayan çalışma", "IC5'in tersi"],
    ["EC6", "Yöntem, veri ve değerlendirme ayrıntısı yetersiz konferans bildirisi ya da hakemsiz ön baskı (aynı tema daha güçlü çalışmalarla temsil ediliyorsa)", "Kanıt düzeyi ve 40–60 kaynak hedefi; tek gözden geçirici yargısı"],
    ["EC7", "Yinelenen kayıt, veri/kod deposu kaydı ya da aynı çalışmanın ikinci sürümü", "Tekilleştirme"],
  ], [700, 5000, 3088])],
  themes: () => {
    const groups = {}; for (const k of S) { const t = bib[k].theme; (groups[t] = groups[t] || []).push(k); }
    const ordr = ["review", "physics", "dataset-synthetic", "early-dl", "transfer", "regression", "fusion", "attention", "multimodal", "synthetic", "dataset-real", "night"];
    return [caption("Tablo", "Dahil edilen çalışmaların birincil temalara göre dağılımı (n = 62)"),
      table(["Tema", "n", "Çalışmalar"], ordr.filter(t => groups[t]).map(t => [themeName[t], String(groups[t].length), "[@" + groups[t].sort((a, b) => bib[a].year - bib[b].year).join("; @") + "]"]), [3400, 600, 4788])];
  },
  datasets: () => [caption("Tablo", "Korpusta kullanılan başlıca veri setleri (bilgiler ilgili çalışmalardan; boyutlar yazarların bildirdiği gibidir)"),
    table(["Veri seti", "Tür", "Boyut / kapsam", "Görüş aralığı / etiket", "Erişim", "Kaynak"], [
      ["FRIDA / FRIDA2", "Sentetik (yol)", "18 / 66 sahne, derinlik haritalı", "Homojen ve heterojen sis; görüş etiketi derinlikten türetilir", "Kayıtla, araştırma amaçlı", "[@tarel2010; @tarel2012]"],
      ["FROSI", "Sentetik (trafik işareti)", "3528 görüntü, 7 sis seviyesi", "Kaynaklarda 50 m–250 m üstü; seviyelerin eşik tanımı belirsiz", "Açık", "[@belaroussi2014; @palvanov2019]"],
      ["Foggy Cityscapes", "Sentetik (kent)", "Yaklaşık 25 000 görüntü (AIR-VIEW aktarımı)", "600 m'ye kadar görüş etiketi", "Açık", "[@sakaridis2018; @airview2025]"],
      ["FACI", "Sentetik (AirSim)", "3000 görüntü", "Piksel düzeyi görüş", "Belirtilmemiş", "[@dmrvisnet]"],
      ["kitti-foggy", "Sentetik (nokta bulutu)", "10 034 görüntü", "Görüş seviyeleri", "Belirtilmemiş", "[@pointcloud2025]"],
      ["FVEI", "Gerçek (otoyol, tek sahne)", "15 000 görüntü; projede 4500'lük kısmi paylaşım", "≤500 m; 500 m = 'veya üstü'", "Veri sahibinden talep", "[@yang2023fvei]"],
      ["FHVI", "Gerçek (otoyol gözetim)", "5165 görüntü", "Ayrık seviyeler", "Talep; projede erişilemedi", "[@xun2022visor]"],
      ["RFID", "Gerçek (84 otoyol kamerası)", "5149 görüntü", "6 sınıf (0–50 m … >1000 m)", "Belirtilmemiş", "[@yan2023wsl]"],
      ["QVEData", "Gerçek (trafik kameraları)", "3236 görüntü", "Sürekli", "Belirtilmemiş", "[@deepquant]"],
      ["JSDG", "Gerçek (262 otoyol kesimi)", "9251 görüntü", "Sürekli + aralık", "Belirtilmemiş", "[@hfgr2025]"],
      ["HKCHC-VD", "Gerçek (tek sabit kamera)", "11 148 görüntü, Biral SWS-100", "0–50 km", "Belirtilmemiş", "[@ratattn2026; @visrcnn2026; @lo2025lmo]"],
      ["CIDET", "Gerçek + meteoroloji", "1000 görüntü", "Elle, referans noktalarıyla", "Açık (Zenodo, CC BY 4.0)", "[@kopecka2025; @cidet_data]"],
      ["AIR-VIEW", "Gerçek (444 FAA sitesi)", "147 182 görüntü", "Sertifikalı görüş ölçer; mil cinsinden", "Açık", "[@airview2025]"],
      ["VisHKO", "Gerçek (Hong Kong Gözlemevi)", "Belirtilmemiş (özet yok)", "Belirtilmemiş", "Belirtilmemiş", "[@vishko2026]"],
      ["Foggy-Ceit 2023 / Foggy CityScapes-DBF", "Gerçek / sentetik (yol)", "Belirtilmemiş (özet düzeyi)", "Görüş seviyeleri", "Belirtilmemiş", "[@iparraguirre2026]"],
      ["Chengdu verisi", "Gerçek + meteoroloji", "27 542 örnek, 288 gün", "Sıralı seviyeler", "Belirtilmemiş", "[@ordinal2026]"],
      ["Deniz sisi verisi", "Gerçek + meteoroloji", "26 788 örnek", "0–20 km", "Belirtilmemiş", "[@seafog2026]"],
    ], [1350, 1450, 1700, 1800, 1250, 1238], { size: 18 })],
  protocol: () => {
    const P2 = S.filter(k => Array.isArray(ex[k].q));
    const lab = v => v === "D" ? "D" : String(v);
    return [caption("Tablo", "Tam metni okunan 18 birincil çalışmada değerlendirme protokolü (Q2: sızıntıya duyarlı bölme, Q4: belirsizlik, Q5: dış test; 0–2, D = değerlendirilemedi)"),
      table(["Çalışma", "Veri", "Bölme / doğrulama", "Q2", "Q4", "Q5"], P2.map(k => ["[@" + k + "]", ex[k].data, ex[k].split, lab(ex[k].q[1]), lab(ex[k].q[3]), lab(ex[k].q[4])]), [900, 3400, 3088, 466, 467, 467], { size: 18 })];
  },
  gaps: () => [caption("Tablo", "Araştırma boşlukları ve dayanak kanıtlar"), table(["Kategori", "Boşluk", "Dayanak", "Kanıt gücü"], [
    ["Bilgi", "Dikkat türlerinin (SE, CBAM, CA) aynı protokolde karşılaştırılmaması; dikkatin fiziksel anlamının bilinmemesi", "[@yan2023wsl; @ratattn2026; @visrcnn2026; @hammn2026]", "Orta (korpusta yokluk)"],
    ["Yöntemsel", "Rastgele bölme, belirsizlik raporlamasının yokluğu, iç içe seçimin olmaması, transfer stratejisi karşılaştırmasının yokluğu", "18 tam metin; [@ordinal2026; @seafog2026; @varma2006]", "Güçlü"],
    ["Ampirik", "Dış veri setinde test ve sentetik→gerçek aktarım kanıtının azlığı; heterojen sis yanlılığının raporlanmaması", "[@airview2025; @synthaiaa2025; @zhang2021sim]", "Güçlü/orta"],
    ["Kuramsal", "Görüş etiketinin tanımı (MOR %5 / %2) belirsiz; fizik bilgili modellerin genelleme koşulları kuramsallaştırılmamış", "[@mor2026; @palvanov2019; @airview2025]", "Orta"],
    ["Pratik", "Çıkarım süresi ve karmaşıklık nadiren raporlanıyor; gece koşulları az çalışılmış", "[@liu2021ldl; @pixelwise2025; @panopticvis2023; @lowlight2024]", "Orta"],
    ["Veri", "Açık, çok kameralı, sertifikalı etiketli veri azlığı; düşük görüş örneklerinin azlığı; Türkiye'ye ait veri yokluğu", "[@airview2025; @rev_atm2024; @yan2023wsl]", "Güçlü"],
    ["Değerlendirme", "Ortak kıyaslama protokolü ve sansürlü etiket kuralları yok", "[@airview2025; @yang2023fvei]", "Orta"],
    ["Teknoloji", "Görsel-dil modellerinin rolü belirsiz; açıklama haritalarının sağlamlığı sınanmamış", "[@ordprompt2026; @visrcnn2026; @gradcam]", "Zayıf/orta"],
  ], [1300, 3600, 2600, 1288])],
};

// ---------- appendices ----------
function appendixA() {
  const rows = [...S].sort((a, b) => (num[a] ?? 999) - (num[b] ?? 999)).map(k => {
    const e = ex[k]; const b = bib[k];
    return ["[@" + k + "]", String(b.year), e.type + "\n" + e.acc, e.task, e.data, e.method + (e.pre && e.pre !== "-" ? "\nÖn eğitim: " + e.pre : "") + (e.att && e.att !== "-" ? "\nDikkat: " + e.att : ""), e.split, e.metric !== "-" ? e.metric + "\n" + e.finding : e.finding, e.limit, e.rel];
  });
  return [H("Ek A. Veri Çıkarım Tablosu", HeadingLevel.HEADING_1),
    P("Erişim: TM = tam metin, KTM = kısmi tam metin, Ö = yalnızca özet, İ = yalnızca ikincil özet. İlgi: Y = yüksek, O = orta, D = düşük proje ilgisi. Yalnızca özete erişilen çalışmalarda özette bulunmayan alanlar '-' ya da 'belirtilmemiş' olarak bırakılmıştır. Tablo ayrıca makine tarafından okunabilir biçimde docs/literature/slr/extraction.json dosyasındadır.", { noIndent: true }),
    caption("Tablo", "Dahil edilen 62 çalışmanın veri çıkarım tablosu"),
    table(["Ref.", "Yıl", "Tür / erişim", "Görev", "Veri", "Yöntem", "Bölme", "Sonuç / bulgu", "Sınırlılık", "İlgi"], rows, [650, 520, 1100, 750, 2000, 2300, 1350, 2400, 2200, 451], { size: 16, cantSplit: false })];
}
function appendixB() {
  const seeds = Object.entries(snow).map(([k, v]) => [k === "0060" ? "[@rev_atm2024]" : k === "0063" ? "[@rev_mtap2023]" : k === "0088" ? "[@yang2023fvei]" : k === "0079" ? "[@li2019jaot]" : k === "0109" ? "[@yan2023wsl]" : k === "0054" ? "[@palvanov2019]" : "[@xun2022visor]", String(v.n_refs), String(v.n_back), String(v.n_fwd)]);
  return [H("Ek B. Arama Kayıtları", HeadingLevel.HEADING_1),
    P("Aramalar 12 Aralık 2026'da OpenAlex, Semantic Scholar ve arXiv'in programlanabilir arayüzleriyle, depodaki run_search.py ve run_search2.py betikleriyle yapılmıştır. Ham yanıtlar raw/ klasöründe, sorgu metinleri queries.json ve search_log.json dosyalarında saklanmaktadır. OpenAlex'te 'title_and_abstract.search' filtresi ve 'publication_year:2010-2026' filtresi, Semantic Scholar'da 'paper/search/bulk' uç noktası ve 'year=2010-2026' parametresi kullanılmıştır. arXiv sorgusu tüm alanlarda çalıştırılmış ve 2010 öncesi kayıtlar sonradan çıkarılmıştır. Tablo 2'de sorguların tam metni verilmiştir. Kartopu adımı aşağıda özetlenmiştir.", { noIndent: true }),
    caption("Tablo", "Kartopu tohum çalışmaları ve OpenAlex ilişki sayıları"),
    table(["Tohum çalışma", "Kaynakça kaydı", "Getirilen kaynak (geriye)", "Atıf (ileriye)"], seeds, [3000, 1900, 1944, 1944]),
    P("Kartopu listelerinden, başlıkta görüş, sis, transfer öğrenme veya dikkat kavramı geçen ve korpusta bulunmayan kayıtlar uygunluk açısından incelenmiştir (snowball.json). Kayıtların bibliyografik doğrulaması verify.py ile Crossref, DataCite ve arXiv üzerinden yapılmıştır (verified_meta.json).", { noIndent: true })];
}
function appendixC() {
  const P2 = S.filter(k => Array.isArray(ex[k].q));
  const rows = P2.map(k => { const q = ex[k].q; const tot = q.filter(v => v !== "D").reduce((a, b) => a + b, 0); const nD = q.filter(v => v === "D").length; return ["[@" + k + "]", ...q.map(String), String(tot) + (nD ? ` (${nD} D)` : "")]; });
  return [H("Ek C. Kalite Değerlendirme Matrisi", HeadingLevel.HEADING_1),
    P("Q1 veri tanımı, Q2 sızıntıya duyarlı bölme, Q3 karşılaştırma tabanları ve metrikler, Q4 belirsizlik raporlaması, Q5 dış test, Q6 veri/kod erişimi. 0 = yok, 1 = kısmen, 2 = tam; D = değerlendirilemedi (toplama katılmaz). Puanlar yalnızca okunan metindeki kanıta dayanır; okunan bölümlerde bulunamayan bir bilgi çalışmanın başka bir yerinde yer alıyor olabilir. Derlemeler ve yalnızca özetine erişilen çalışmalar puanlanmamıştır.", { noIndent: true }),
    caption("Tablo", "Tam metni okunan 18 birincil çalışmanın kalite puanları"),
    table(["Çalışma", "Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Toplam (/12)"], rows, [1800, 800, 800, 800, 800, 800, 800, 2188]),
    P("Derleme notu: Tam metni okunan derleme [@rev_atm2024] arama stratejisi, dahil etme ölçütü ve kalite değerlendirmesi raporlamamaktadır; diğer üç derlemenin tam metnine erişilemediği için yöntem bölümlerinin varlığı değerlendirilememiştir.", { noIndent: true })];
}
function appendixD() {
  return [H("Ek D. Boşluk Matrisi", HeadingLevel.HEADING_1),
    P("Aşağıdaki matris her boşluk kategorisini, ilgili araştırma sorusunu, projenin o boşluğu ele alıp almadığını ve önerilen sonraki adımı gösterir.", { noIndent: true }),
    caption("Tablo", "Boşluk matrisi ve projenin kapsamı"),
    table(["Boşluk", "RQ", "Projede ele alınıyor mu?", "Önerilen sonraki adım"], [
      ["Bilgi: dikkat türleri karşılaştırması", "RQ3", "Evet: SE, CBAM, CA; VGG ve ResNet; farklı katmanlar", "Çok kameralı veride tekrar"],
      ["Yöntemsel: sızıntı, belirsizlik, iç içe seçim", "RQ5", "Evet: iç içe CV, 3 tohum, gün gruplu CV, ön kayıt", "Ortak değerlendirme protokolü önerisi"],
      ["Ampirik: dış test, sentetik→gerçek", "RQ4", "Kısmen: FRIDA heterojen, CIDET; FROSI planlı", "Çok kameralı açık veri (ör. AIR-VIEW) ile test"],
      ["Kuramsal: görüş ölçeği tanımı", "RQ4–5", "Kısmen: %2 ↔ MOR dönüşümü açık; FROSI iki ölçek", "Veri setlerinde eşik tanımının zorunlu raporlanması"],
      ["Pratik: karmaşıklık, gece", "RQ5", "Kısmen: 47 adayın süre/parametre ölçümü; gece yok", "Gece verisiyle değerlendirme"],
      ["Veri: açık çok kameralı veri, Türkiye verisi", "RQ4", "Hayır: tek sahneli FVEI", "Ulusal eş konumlu kamera + görüş ölçer veri seti"],
      ["Değerlendirme: ortak kıyaslama, sansürlü etiket", "RQ5", "Kısmen: 500 m sansürlü etiket metrik dışı", "Sansürlü etiket kuralının standartlaşması"],
      ["Teknoloji: açıklanabilirlik sağlamlığı, VLM", "RQ3, RQ5", "Kısmen: Grad-CAM sağlamlık testi; VLM yok", "Açıklama yöntemlerinin karşılaştırmalı sınanması"],
    ], [2500, 900, 2900, 2488])];
}
function appendixE() {
  const out = [H("Ek E. Seçim Kayıtları", HeadingLevel.HEADING_1),
    P("Özet/uygunluk aşamasında dışlanan 79 kayıt, dışlama ölçütüne göre aşağıda listelenmiştir. Kayıt numaraları (R…) depodaki records.csv dosyasına karşılık gelir. Otomatik ön eleme ve başlık taramasında dışlanan kayıtların tamamı records.csv ve screen_list.txt dosyalarında izlenebilir.", { noIndent: true }),
    caption("Tablo", "Özet/uygunluk aşamasında dışlanan kayıtlar")];
  const rows = Object.entries(sel.excluded).map(([c, v]) => [c, String(v.length), v.map(x => `${x.rid} (${x.year}) ${x.title.length > 70 ? x.title.slice(0, 70) + "…" : x.title}`).join("\n")]);
  out.push(table(["Ölçüt", "n", "Kayıtlar"], rows, [2200, 500, 6088], { size: 16, cantSplit: false }));
  out.push(P("Veri tabanı aramasından dahil edilen 45 kaydın numaraları: " + sel.included_db.map(x => x.rid).join(", ") + ". Kartopu ile eklenen 10 çalışma: " + citeText(["hautiere2006", "tarel2010", "tarel2012", "babari2011", "belaroussi2014", "chaabani2018", "you2018", "diffreg2024", "visrcnn2026", "wang2020mm"]) + ". Kartopunda değerlendirilip özeti bulunamadığı için dışlanan çalışma: R. Babari ve diğ., Transportation Research Part C: Emerging Technologies, 2012, doi: 10.1016/j.trc.2011.11.012.", { noIndent: true, before: 120 }));
  out.push(P("Çapraz kontrolde (13.12.2026) değerlendirilen 10 aday: dahil edilen 7 çalışma " + citeText(["iparraguirre2026", "liang2024night", "vishko2026", "outay2019", "wang2023jmse", "murray2026", "chen2022rnn"]) + ". Bunlardan R0491 ve R0767 otomatik ön eleme ya da başlık taramasında, R0059 (özet yok, ikincil özet sonradan bulundu) ve R0098 (görüntü özniteliği içerdiği hâlde 'görüntü dışı' olarak sınıflandırılmıştı) özet aşamasında elenmişti; yukarıdaki dışlama listesi ilk eleme kaydını gösterdiği için değiştirilmemiştir. Dışlanan 3 aday: Chen ve diğ., Journal of Visual Communication and Image Representation, 2026, doi: 10.1016/j.jvcir.2026.104770 (özet yok, EC3); Shankar ve Sahana, Journal of Atmospheric and Solar-Terrestrial Physics, 2026, doi: 10.1016/j.jastp.2026.106762 (özet yok, EC3); Shankar ve Sahana, Research Square ön baskısı, 2026, doi: 10.21203/rs.3.rs-8678337/v1 (hakemsiz ön baskı, EC6; R0535).", { noIndent: true, before: 120 }));
  return out;
}
function appendixF() {
  return [H("Ek F. PRISMA 2020 Uyum Kontrolü", HeadingLevel.HEADING_1),
    P("PRISMA 2020 kontrol listesinin temel maddelerinin bu taramada nasıl karşılandığı aşağıda özetlenmiştir. PRISMA akış şeması Şekil 1'dedir.", { noIndent: true }),
    caption("Tablo", "PRISMA 2020 temel maddelerine uyum"),
    table(["Madde", "Durum", "Yer / açıklama"], [
      ["Başlık, özet", "Uygulandı", "Kapak; Özet ve Abstract"],
      ["Gerekçe ve amaçlar", "Uygulandı", "Bölüm 1.2–1.4"],
      ["Uygunluk ölçütleri", "Uygulandı", "Tablo 3"],
      ["Bilgi kaynakları ve arama", "Uygulandı", "Bölüm 3.3–3.4, Tablo 2, Ek B"],
      ["Seçim süreci", "Kısmen", "Tek gözden geçirici; otomatik ön eleme; yapay zeka raporlarıyla çapraz kontrol (Bölüm 3.2, 3.6, 3.8)"],
      ["Veri toplama ve veri öğeleri", "Uygulandı", "Bölüm 3.9, Ek A"],
      ["Yanlılık riski / kalite", "Kısmen", "Alan-özgü ölçek (Bölüm 3.10, Ek C); klinik araçlar uygun değil"],
      ["Etki ölçüleri ve sentez", "Uyarlandı", "Meta-analiz geçersiz; tematik sentez (Bölüm 3.11, 5)"],
      ["Raporlama yanlılığı", "Kısmen", "Olumsuz sonuç raporlama eksikliği Bölüm 5.8'de tartışıldı"],
      ["Kanıtın kesinliği", "Kısmen", "Tablo 7'de kanıt gücü nitel olarak"],
      ["Akış şeması", "Uygulandı", "Şekil 1"],
      ["Sınırlılıklar", "Uygulandı", "Bölüm 9.2"],
      ["Protokol kaydı", "Uygulanmadı", "Önceden kayıt yok (Bölüm 3.2)"],
      ["Finansman, çıkar çatışması", "Uygulandı", "TÜBİTAK 2209-A desteği; çıkar çatışması yok"],
      ["Veri, kod ve materyal erişimi", "Uygulandı", "docs/literature/slr klasörü"],
    ], [3000, 1500, 4288])];
}
function appendixG() {
  const items = [
    "Kaynakçadaki her kayıt Crossref, DataCite ya da arXiv üzerinden doğrulandı; DOI'siz tek teknik rapor ikincil kaynak kaydıyla doğrulandı.",
    "Metindeki her atıf numarası kaynakçada bir kayda karşılık geliyor; kaynakçadaki her kayıt metinde en az bir kez atıf alıyor (betik denetimi).",
    "Atıflar ilk kullanım sırasına göre numaralandırıldı (IEEE).",
    "Yalnızca özetine erişilen çalışmalar için özette bulunmayan bilgi raporlanmadı; erişim düzeyi her çalışma için Ek A'da belirtildi.",
    "Farklı veri setlerindeki sayısal sonuçlar eşdeğer kabul edilmedi; meta-analiz yapılmadı.",
    "Erişilemeyen veri tabanları aranmış gibi gösterilmedi (Bölüm 3.3).",
    "Sayısal arama sonuçları API yanıtlarından kaydedildi; tahmini sayı kullanılmadı.",
    "Projenin tamamlanan ve planlanan işleri ayrı raporlandı; özgünlük iddiası sınırlarıyla birlikte verildi (Bölüm 8.2).",
    "Biçim: A4, Times New Roman, gövde 12 pt, 1,5 satır aralığı, iki yana yaslı, ilk satır girintisi 1,25 cm, kenar boşlukları sol 3 cm, diğerleri 2,5 cm; tablolar 8–10 pt; tablo başlıkları üstte, şekil başlıkları altta.",
    "İçindekiler, tablolar ve şekiller listeleri Word alanlarıdır; dosya açıldığında alanların güncellenmesi istenir.",
  ];
  return [H("Ek G. Son Kalite Kontrol Listesi", HeadingLevel.HEADING_1), ...items.map(t => bullet(t))];
}

// ---------- assemble ----------
function render(blocks) {
  const out = [];
  for (const b of blocks) {
    if (b.h1) out.push(H(b.h1, HeadingLevel.HEADING_1));
    else if (b.h2) out.push(H(b.h2, HeadingLevel.HEADING_2));
    else if (b.h3) out.push(H(b.h3, HeadingLevel.HEADING_3));
    else if (b.p) out.push(P(b.p));
    else if (b.bullet) out.push(bullet(b.bullet));
    else if (b.table) { out.push(...TABLES[b.table]()); out.push(spacer()); }
    else if (b.figure === "prisma") {
      const img = fs.readFileSync(path.join(HERE, "prisma_flow.png"));
      out.push(new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 60 }, children: [new ImageRun({ type: "png", data: img, transformation: { width: 560, height: Math.round(560 * 1518 / 1652) }, altText: { title: "PRISMA akış şeması", description: "PRISMA 2020 akış şeması", name: "prisma" } })] }));
      out.push(caption("Şekil", "PRISMA 2020 akış şeması (veri tabanları, kartopu, çapraz kontrol ve seçim aşamaları)"));
    }
  }
  return out;
}
const pageBreak = () => new Paragraph({ children: [new PageBreak()] });
const centered = (t, size, bold, after = 200) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after, line: 276 }, children: [new TextRun({ text: t, font: FONT, size, bold, color: "000000" })] });
const unnumHead = (t) => new Paragraph({ alignment: AlignmentType.LEFT, spacing: { before: 240, after: 160 }, children: [new TextRun({ text: t, font: FONT, size: 28, bold: true })] });

// cover
const cover = [
  new Paragraph({ spacing: { before: 2400 }, children: [] }),
  centered("TÜBİTAK 2209-A ARAŞTIRMA PROJESİ", 24, true, 400),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 400, line: 300 }, children: [new TextRun({ text: A.title, font: FONT, size: 36, bold: true })] }),
  centered(A.subtitle, 22, false, 1200),
  ...A.coverLines.map(l => centered(l, 22, false, 120)),
];
// front matter
const front = [
  unnumHead("Özet"), ...A.ozet.map(t => P(t)), P("**Anahtar kelimeler:** " + A.anahtar, { noIndent: true }), pageBreak(),
  unnumHead("Abstract"), ...A.abstract.map(t => P(t)), P("**Keywords:** " + A.keywords, { noIndent: true }), pageBreak(),
  unnumHead("İçindekiler"), new TableOfContents("İçindekiler", { hyperlink: true, headingStyleRange: "1-3" }), pageBreak(),
  unnumHead("Tablolar Listesi"), new TableOfContents("Tablolar", { hyperlink: true, captionLabelIncludingNumbers: "Tablo" }),
  unnumHead("Şekiller Listesi"), new TableOfContents("Şekiller", { hyperlink: true, captionLabelIncludingNumbers: "Şekil" }), pageBreak(),
  unnumHead("Kısaltmalar Listesi"), table(["Kısaltma", "Açıklama"], A.abbreviations, [1800, 6988]), pageBreak(),
];
// body (order matters for citation numbering)
const body = [...render(A.chapters), ...render(B)];
// appendices: render A..G in order so numbering continues; Appendix A landscape
const apxA = appendixA();
const apxRest = [...appendixB(), spacer(), ...appendixC(), spacer(), ...appendixD(), spacer(), ...appendixE(), spacer(), ...appendixF(), spacer(), ...appendixG()];
// bibliography (after all citations resolved)
const used = new Set(order);
const unused = Object.keys(bib).filter(k => !used.has(k));
if (unused.length) { console.error("UNCITED:", unused.join(", ")); }
const biblio = [H("Kaynakça", HeadingLevel.HEADING_1), ...order.map((k, i) => new Paragraph({ alignment: AlignmentType.LEFT, spacing: { after: 80, line: 276 }, indent: { left: 567, hanging: 567 },
  children: [new TextRun({ text: `[${i + 1}]\t`, font: FONT, size: 22 }), new TextRun({ text: bib[k].ref, font: FONT, size: 22 })], tabStops: [{ type: "left", position: 567 }] }))];

const footer = () => new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 22 })] })] });
const portrait = { page: { size: { width: 11906, height: 16838 }, margin: { top: 1417, bottom: 1417, left: 1701, right: 1417 } } };
const landscape = { page: { size: { width: 11906, height: 16838, orientation: PageOrientation.LANDSCAPE }, margin: { top: 1417, bottom: 1417, left: 1701, right: 1417 } } };

const hstyle = (size, opts = {}) => ({ run: { font: FONT, size, bold: true, italics: !!opts.italics, color: "000000" }, paragraph: { spacing: { before: opts.before ?? 240, after: opts.after ?? 120, line: 360 }, keepNext: true, keepLines: true } });
const doc = new Document({
  creator: "İlayda Öztürk", title: A.title, description: "Sistematik literatür taraması", features: { updateFields: true },
  styles: {
    default: { document: { run: { font: FONT, size: 24, color: "000000" }, paragraph: { spacing: { line: 360, after: 120 } } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", run: { font: FONT, size: 36, bold: true, color: "000000" }, paragraph: { alignment: AlignmentType.CENTER, spacing: { before: 0, after: 240 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, ...hstyle(28, { before: 360, after: 180 }), paragraph: { ...hstyle(28, { before: 360, after: 180 }).paragraph, outlineLevel: 0, pageBreakBefore: false } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, ...hstyle(24), paragraph: { ...hstyle(24).paragraph, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true, ...hstyle(24, { italics: true, before: 180, after: 100 }), paragraph: { ...hstyle(24, { before: 180, after: 100 }).paragraph, outlineLevel: 2 } },
      { id: "TOC1", name: "toc 1", basedOn: "Normal", run: { font: FONT, size: 24 }, paragraph: { spacing: { after: 60, line: 276 } } },
      { id: "TOC2", name: "toc 2", basedOn: "Normal", run: { font: FONT, size: 24 }, paragraph: { indent: { left: 240 }, spacing: { after: 40, line: 276 } } },
      { id: "TOC3", name: "toc 3", basedOn: "Normal", run: { font: FONT, size: 24 }, paragraph: { indent: { left: 480 }, spacing: { after: 40, line: 276 } } },
      { id: "TableofFigures", name: "table of figures", basedOn: "Normal", run: { font: FONT, size: 24 }, paragraph: { spacing: { after: 60, line: 276 } } },
      { id: "Caption", name: "caption", basedOn: "Normal", run: { font: FONT, size: 22 } },
    ],
  },
  numbering: { config: [{ reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 567, hanging: 283 } }, run: { font: FONT } } }] }] },
  sections: [
    { properties: { ...portrait, titlePage: true }, children: cover },
    { properties: { ...portrait }, footers: { default: footer() }, children: [...front, ...body, pageBreak(), ...biblio] },
    { properties: { ...landscape }, footers: { default: footer() }, children: apxA },
    { properties: { ...portrait }, footers: { default: footer() }, children: apxRest },
  ],
});
// the bibliography is rendered before Appendix A, but appendix citations of already-cited keys reuse numbers; new keys there would be missing
const out = process.argv[2] || path.join(HERE, "SLR.docx");
Packer.toBuffer(doc).then(buf => { fs.writeFileSync(out, buf); console.log("written", out, "refs", order.length, "tables", tableNo, "figs", figNo); });
