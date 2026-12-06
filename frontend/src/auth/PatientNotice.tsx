/** Hasta yükleme ekranının üstünde tek satırlık, sakin test uyarısı. */
export default function PatientNotice() {
  return (
    <p className="patient-notice" role="note">
      <svg viewBox="0 0 20 20" aria-hidden="true">
        <circle cx="10" cy="10" r="8" />
        <path d="M10 9 V14 M10 6.2 V6.3" />
      </svg>
      <span>
        Fotoğraflarınız yalnızca bu deneme sürümünü test etmek için kullanılır; teşhis veya tedavi amacı taşımaz.
      </span>
    </p>
  )
}
