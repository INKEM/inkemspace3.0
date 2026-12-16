import { createRoot } from 'react-dom/client'
import { Admin, Unsubscribe } from '../src/components/comment/Admin'
const admin = location.pathname.startsWith('/admin')
document.title = (admin ? '留言管理' : '回复提醒') + ' · 一杯为品'
createRoot(document.getElementById('app')!).render(admin ? <Admin /> : <Unsubscribe />)
