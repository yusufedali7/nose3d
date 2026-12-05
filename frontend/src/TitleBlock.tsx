/** Teknik çizim antet kutusu: her ekranın sağ altında, alt bilginin yanında durur. */
export default function TitleBlock({ sheetNo, viewLabel }: { sheetNo: string; viewLabel: string }) {
  const date = new Date().toLocaleDateString('tr-TR', { day: '2-digit', month: '2-digit', year: 'numeric' })
  return (
    <div className="title-block" aria-label="Pafta bilgisi">
      <div>
        <small>Başlık</small>
        <span className="title-block-name">BURUN SİMÜLASYONU</span>
      </div>
      <div>
        <small>Pafta No</small>
        <span>{sheetNo}</span>
      </div>
      <div>
        <small>Ölçek</small>
        <span>1:1</span>
      </div>
      <div>
        <small>Görünüm</small>
        <span>{viewLabel}</span>
      </div>
      <div>
        <small>Tarih</small>
        <span>{date}</span>
      </div>
    </div>
  )
}
