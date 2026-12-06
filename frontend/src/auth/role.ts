/** Kullanıcı rolü. Gerçek kimlik doğrulama yok (demo); rol yalnızca adres çubuğundaki hash'ten gelir. */
export type Role = 'patient' | 'doctor'

export const ROLE_HASH: Record<Role, string> = {
  patient: '#/hasta',
  doctor: '#/doktor',
}

export const ROLE_LABEL: Record<Role, string> = {
  patient: 'Hasta',
  doctor: 'Doktor',
}

export const LOGIN_HASH = '#/giris'
