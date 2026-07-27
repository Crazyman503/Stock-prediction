import { useEffect, useState } from 'react'
import { wsBaseUrl } from '../api/stockApi'

interface LivePrice {
  symbol: string
  date: string
  close: number
  volume: number
}

export function useWebSocket(symbol: string) {
  const [price, setPrice] = useState<LivePrice | null>(null)
  const [connected, setConnected] = useState(false)

  useEffect(() => {
    if (!symbol) return
    const socket = new WebSocket(`${wsBaseUrl}/ws/${symbol}`)
    socket.onopen = () => setConnected(true)
    socket.onclose = () => setConnected(false)
    socket.onerror = () => setConnected(false)
    socket.onmessage = (event) => {
      try {
        setPrice(JSON.parse(event.data))
      } catch {
        setPrice(null)
      }
    }
    return () => socket.close()
  }, [symbol])

  return { price, connected }
}
