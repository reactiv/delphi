import { useEffect, useRef, useState } from 'react'

const wsProto = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
const WS_BASE = `${wsProto}//${window.location.host}`

export function useWebSocket<T>(
  path: string,
  onMessage: (data: T) => void,
  enabled = true,
) {
  const wsRef = useRef<WebSocket | null>(null)
  const [isConnected, setIsConnected] = useState(false)
  const onMessageRef = useRef(onMessage)
  onMessageRef.current = onMessage

  useEffect(() => {
    if (!enabled) return

    let ws: WebSocket
    let reconnectTimer: ReturnType<typeof setTimeout>

    function connect() {
      ws = new WebSocket(`${WS_BASE}${path}`)
      wsRef.current = ws

      ws.onopen = () => setIsConnected(true)

      ws.onmessage = (ev) => {
        try {
          const data = JSON.parse(ev.data)
          onMessageRef.current(data)
        } catch {
          // ignore parse errors
        }
      }

      ws.onclose = () => {
        setIsConnected(false)
        reconnectTimer = setTimeout(connect, 2000)
      }

      ws.onerror = () => {
        ws.close()
      }
    }

    connect()

    return () => {
      clearTimeout(reconnectTimer)
      if (ws) {
        ws.onclose = null
        ws.close()
      }
      setIsConnected(false)
    }
  }, [path, enabled])

  return { isConnected, ws: wsRef }
}
