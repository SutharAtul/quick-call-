import React, { useState, useEffect, useRef, useCallback } from 'react';

/**
 * JusBid AI Concierge & Hotel Assistant Widget
 *
 * Clean, spacious modern travel-concierge UI with:
 * - Welcome prompt cards & personalized greeting
 * - "Working on your request..." step indicator
 * - Rich Hotel Cards + properly formatted markdown responses
 * - Voice-to-Text (Web Speech API) & Quick Call modal
 */

export interface ChatSource {
    title?: string;
    document_id?: string;
    score?: number;
}

export interface HotelCardData {
    hotel_id?: string;
    name: string;
    city?: string;
    state?: string;
    star_rating?: number | null;
    rating?: number | null;
    room_name?: string;
    rate_plan?: string;
    actual_price?: number | null;
    bid_price?: number | null;
    discount_percentage?: number | null;
    amenities?: string[];
}

export interface ChatMessage {
    id: string;
    sender: 'user' | 'bot';
    text: string;
    timestamp: string;
    steps?: string[];
    suggestions?: string[];
    hotels?: HotelCardData[];
    sources?: ChatSource[];
    escalation?: boolean;
}

export interface ChatbotWidgetProps {
    apiUrl?: string;
    mode?: 'floating' | 'embedded';
    title?: string;
    userName?: string;
    launcherIcon?: string;
    initialOpen?: boolean;
    defaultSound?: boolean;
    reservationId?: string;
    guestEmail?: string;
    guestPhone?: string;
    customerId?: string;
    authToken?: string;
    city?: string;
    country?: string;
    checkin?: string;
    checkout?: string;
    rooms?: number;
    adults?: number;
    children?: number;
}

// Web Audio API Synthesized Chimes
class AudioNotifier {
    private ctx: AudioContext | null = null;

    init() {
        if (!this.ctx && typeof window !== 'undefined') {
            const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
            if (AudioCtx) this.ctx = new AudioCtx();
        }
    }

    playSend() {
        try {
            this.init();
            if (!this.ctx) return;
            if (this.ctx.state === 'suspended') this.ctx.resume();
            const osc = this.ctx.createOscillator();
            const gain = this.ctx.createGain();
            osc.type = 'sine';
            osc.frequency.setValueAtTime(520, this.ctx.currentTime);
            osc.frequency.exponentialRampToValueAtTime(880, this.ctx.currentTime + 0.12);
            gain.gain.setValueAtTime(0.08, this.ctx.currentTime);
            gain.gain.exponentialRampToValueAtTime(0.001, this.ctx.currentTime + 0.12);
            osc.connect(gain);
            gain.connect(this.ctx.destination);
            osc.start();
            osc.stop(this.ctx.currentTime + 0.12);
        } catch (_) { }
    }

    playReceive() {
        try {
            this.init();
            if (!this.ctx) return;
            if (this.ctx.state === 'suspended') this.ctx.resume();
            const osc1 = this.ctx.createOscillator();
            const osc2 = this.ctx.createOscillator();
            const gain = this.ctx.createGain();
            osc1.type = 'triangle';
            osc2.type = 'sine';
            osc1.frequency.setValueAtTime(659.25, this.ctx.currentTime);
            osc1.frequency.setValueAtTime(880, this.ctx.currentTime + 0.08);
            osc2.frequency.setValueAtTime(1318.5, this.ctx.currentTime);
            gain.gain.setValueAtTime(0.07, this.ctx.currentTime);
            gain.gain.exponentialRampToValueAtTime(0.001, this.ctx.currentTime + 0.22);
            osc1.connect(gain);
            osc2.connect(gain);
            gain.connect(this.ctx.destination);
            osc1.start();
            osc2.start();
            osc1.stop(this.ctx.currentTime + 0.22);
            osc2.stop(this.ctx.currentTime + 0.22);
        } catch (_) { }
    }
}

const audioNotifier = new AudioNotifier();

export function BotAvatarIcon({ size = 42 }: { size?: number }) {
    return (
        <div
            style={{
                width: size,
                height: size,
                borderRadius: '50%',
                background: 'linear-gradient(135deg, #c7d2fe 0%, #a5b4fc 50%, #818cf8 100%)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                overflow: 'hidden',
                boxShadow: '0 2px 6px rgba(99, 102, 241, 0.25)',
                border: '2px solid #ffffff',
                flexShrink: 0,
            }}
        >
            <svg width={Math.round(size * 0.78)} height={Math.round(size * 0.78)} viewBox="0 0 40 40" fill="none">
                <circle cx="20" cy="20" r="18" fill="url(#botGlow)" opacity="0.6" />
                <rect x="5" y="14" width="3" height="8" rx="1.5" fill="#ffffff" />
                <rect x="32" y="14" width="3" height="8" rx="1.5" fill="#ffffff" />
                <rect x="7" y="7" width="26" height="22" rx="11" fill="#ffffff" />
                <rect x="10" y="12" width="20" height="11" rx="5.5" fill="#1e1b4b" />
                <rect x="13.5" y="16" width="4.5" height="2.2" rx="1.1" fill="#38bdf8" />
                <rect x="22" y="16" width="4.5" height="2.2" rx="1.1" fill="#38bdf8" />
                <path d="M12 32 C12 28, 16 26.5, 20 26.5 C24 26.5, 28 28, 28 32 C28 35, 12 35, 12 32 Z" fill="#ffffff" />
                <path d="M15 32 C15 29, 17 28.5, 20 28.5 C23 28.5, 25 29, 25 32" fill="#3b82f6" opacity="0.7" />
                <defs>
                    <radialGradient id="botGlow" cx="50%" cy="50%" r="50%">
                        <stop offset="0%" stopColor="#ffffff" />
                        <stop offset="100%" stopColor="#6366f1" />
                    </radialGradient>
                </defs>
            </svg>
        </div>
    );
}

function SparkleIcon({ size = 18 }: { size?: number }) {
    return (
        <svg width={size} height={size} viewBox="0 0 24 24" fill="none">
            <path
                d="M12 2L14.3 9.7L22 12L14.3 14.3L12 22L9.7 14.3L2 12L9.7 9.7L12 2Z"
                fill="url(#jbSparkleGrad)"
            />
            <defs>
                <linearGradient id="jbSparkleGrad" x1="2" y1="2" x2="22" y2="22" gradientUnits="userSpaceOnUse">
                    <stop stopColor="#e11d48" />
                    <stop offset="1" stopColor="#0b2253" />
                </linearGradient>
            </defs>
        </svg>
    );
}

function HotelPromptIcon() {
    return (
        <div className="jb-prompt-icon-box">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#e11d48" strokeWidth="1.8">
                <path d="M3 21h18" />
                <path d="M5 21V7l8-4v18" />
                <path d="M19 21V11l-6-4" />
                <path d="M9 9v.01M9 12v.01M9 15v.01M9 18v.01" strokeWidth="2.2" strokeLinecap="round" />
            </svg>
        </div>
    );
}

export default function ChatbotWidget({
    apiUrl = (typeof import.meta !== 'undefined' && (import.meta as any).env?.VITE_AI_API_URL) || 'http://127.0.0.1:8000',
    mode = 'floating',
    title = 'JusBid',
    userName = 'Guest',
    launcherIcon = '/chatbot-launcher.png',
    initialOpen = false,
    defaultSound = true,
    reservationId,
    guestEmail,
    guestPhone,
    customerId,
    authToken,
    city,
    country,
    checkin,
    checkout,
    rooms,
    adults,
    children,
}: ChatbotWidgetProps) {
    const [isOpen, setIsOpen] = useState(mode === 'embedded' ? true : initialOpen);
    const [isClosing, setIsClosing] = useState(false);

    const handleOpen = () => {
        setIsClosing(false);
        setIsOpen(true);
    };

    const handleClose = () => {
        if (isClosing) return;
        setIsClosing(true);
        setTimeout(() => {
            setIsOpen(false);
            setIsClosing(false);
        }, 220);
    };
    const [soundEnabled, setSoundEnabled] = useState(defaultSound);
    const [messages, setMessages] = useState<ChatMessage[]>([]);
    const [inputText, setInputText] = useState('');
    const [isLoading, setIsLoading] = useState(false);
    const [loadingContext, setLoadingContext] = useState<'hotel' | 'bidding' | 'booking' | 'policy' | 'chat'>('chat');
    const [thinkingStep, setThinkingStep] = useState(0);
    const [expandedSteps, setExpandedSteps] = useState<Record<string, boolean>>({});
    const [serverStatus, setServerStatus] = useState<'online' | 'offline' | 'checking'>('checking');

    const detectLoadingContext = (q: string): 'hotel' | 'bidding' | 'booking' | 'policy' | 'chat' => {
        const lower = q.toLowerCase();
        if (/(quick-bid|quick bid|\bbid\b|\bbidding\b|\bauction\b|reserve price|offer)/.test(lower)) {
            return 'bidding';
        }
        if (/(res-|bk-|my booking|my reservation|booking status|my room|check my booking)/.test(lower)) {
            return 'booking';
        }
        if (/(refund|cancel|payment|billing|invoice|password|2fa|kyc|security|voucher|verify)/.test(lower)) {
            return 'policy';
        }
        if (/(hotel|hotels|udaipur|delhi|pool|breakfast|price|cheapest|budget|luxury|stay|room|properties|property)/.test(lower)) {
            return 'hotel';
        }
        return 'chat';
    };

    const LOADING_COPY = {
        bidding: {
            titles: ['Thinking about your bidding question...', 'Checking JusBid bidding rules...', 'Preparing a clear explanation...'],
            steps: ['Understanding your bidding question', 'Reviewing JusBid Quick-Bid & auction rules...', 'Putting together a clear answer...'],
            subtext: 'Checking how Quick-Bid pricing, offers, and auction rules work.',
        },
        booking: {
            titles: ['Looking up your reservation...', 'Checking booking details...', 'Preparing your stay summary...'],
            steps: ['Understanding your booking inquiry', 'Checking reservation records...', 'Verifying dates, room & stay details...'],
            subtext: 'Retrieving your reservation details securely.',
        },
        policy: {
            titles: ['Checking JusBid policies...', 'Reviewing support guidelines...', 'Preparing your answer...'],
            steps: ['Understanding your support question', 'Checking verified JusBid policy docs...', 'Summarizing the exact details for you...'],
            subtext: 'Reviewing our official guest policies to give you accurate info.',
        },
        hotel: {
            titles: ['Thinking about your stay...', 'Searching hotel listings...', 'Putting together your options...'],
            steps: ['Understanding what you need', 'Browsing hotel listings & prices...', 'Comparing best matches for comfort & value...'],
            subtext: 'Checking live hotel options, prices, and amenities for your stay.',
        },
        chat: {
            titles: ['Thinking...', 'Preparing a reply...', 'Almost ready...'],
            steps: ['Reading your message', 'Putting together a helpful reply...', 'Finishing up...'],
            subtext: 'Just a moment!',
        },
    };

    // Progress through live thinking/searching stages while waiting for model response
    useEffect(() => {
        if (!isLoading) {
            setThinkingStep(0);
            return;
        }
        setThinkingStep(0);
        const t1 = setTimeout(() => setThinkingStep(1), 800);
        const t2 = setTimeout(() => setThinkingStep(2), 1800);
        return () => {
            clearTimeout(t1);
            clearTimeout(t2);
        };
    }, [isLoading]);

    const [suggestedPrompts] = useState<string[]>([
        'I want to see properties with complimentary breakfast',
        'Show me properties with swimming pool.',
        'Recommend me good budget friendly properties',
    ]);

    // Quick Call Modal state
    const [showQuickCall, setShowQuickCall] = useState(false);
    const [quickCallForm, setQuickCallForm] = useState({ name: '', phone: '', topic: '' });
    const [quickCallSuccess, setQuickCallSuccess] = useState(false);

    // Copied message tooltip state
    const [copiedId, setCopiedId] = useState<string | null>(null);

    const messagesEndRef = useRef<HTMLDivElement>(null);
    const inputRef = useRef<HTMLInputElement>(null);

    // Voice-to-Text (Speech Recognition) state
    const [isListening, setIsListening] = useState(false);
    const recognitionRef = useRef<any>(null);

    useEffect(() => {
        return () => {
            if (recognitionRef.current) {
                try {
                    recognitionRef.current.stop();
                } catch (_) { }
            }
        };
    }, []);

    const toggleVoiceRecognition = () => {
        if (isListening) {
            if (recognitionRef.current) {
                try {
                    recognitionRef.current.stop();
                } catch (_) { }
            }
            setIsListening(false);
            return;
        }

        const SpeechRecognition =
            typeof window !== 'undefined' &&
            ((window as any).SpeechRecognition || (window as any).webkitSpeechRecognition);

        if (!SpeechRecognition) {
            alert('Voice-to-text speech recognition is not supported in this browser. Please use Chrome, Edge, or Safari.');
            return;
        }

        try {
            const recognition = new SpeechRecognition();
            recognition.continuous = false;
            recognition.interimResults = true;
            recognition.lang = 'en-US';

            recognition.onstart = () => setIsListening(true);
            recognition.onresult = (event: any) => {
                const transcript = Array.from(event.results)
                    .map((result: any) => result[0].transcript)
                    .join('');
                setInputText(transcript);
            };
            recognition.onerror = () => setIsListening(false);
            recognition.onend = () => setIsListening(false);

            recognitionRef.current = recognition;
            recognition.start();
        } catch (err) {
            console.error('Error starting speech recognition:', err);
            setIsListening(false);
        }
    };

    // Check health once on mount
    useEffect(() => {
        let isMounted = true;
        const cleanUrl = apiUrl.replace(/\/+$/, '');

        async function checkHealth() {
            try {
                const res = await fetch(`${cleanUrl}/health`);
                if (res.ok && isMounted) {
                    setServerStatus('online');
                } else if (isMounted) {
                    setServerStatus('offline');
                }
            } catch (_) {
                if (isMounted) setServerStatus('offline');
            }
        }

        checkHealth();
        return () => {
            isMounted = false;
        };
    }, [apiUrl]);

    const scrollToBottom = useCallback(() => {
        messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
    }, []);

    useEffect(() => {
        if (isOpen) {
            scrollToBottom();
        }
    }, [messages, isLoading, isOpen, scrollToBottom]);

    const handleSend = async (textToSend?: string) => {
        const text = (textToSend || inputText).trim();
        if (!text || isLoading) return;

        if (soundEnabled) audioNotifier.playSend();

        const timeStr = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
        const userMsg: ChatMessage = {
            id: `u-${Date.now()}`,
            sender: 'user',
            text,
            timestamp: timeStr,
        };

        setMessages((prev) => [...prev, userMsg]);
        setInputText('');
        setLoadingContext(detectLoadingContext(text));
        setIsLoading(true);

        const cleanUrl = apiUrl.replace(/\/+$/, '');

        try {
            const recentHistory = messages
                .slice(-6)
                .map((m) => ({
                    role: m.sender === 'user' ? 'user' : 'assistant',
                    content: m.text,
                }));

            const urlParams = typeof window !== 'undefined'
                ? new URLSearchParams(window.location.search)
                : null;

            const activeCity = city || urlParams?.get('city') || undefined;
            const activeCountry = country || urlParams?.get('country') || undefined;
            const activeCheckin = checkin || urlParams?.get('checkin') || undefined;
            const activeCheckout = checkout || urlParams?.get('checkout') || undefined;
            const activeRooms = rooms ?? (urlParams?.get('room') ? Number(urlParams.get('room')) : undefined);
            const activeAdults = adults ?? (urlParams?.get('adult') ? Number(urlParams.get('adult')) : undefined);
            const activeChildren = children ?? (urlParams?.get('child') ? Number(urlParams.get('child')) : undefined);

            const payload: Record<string, any> = {
                question: text,
                history: recentHistory,
                ...(reservationId ? { reservation_id: reservationId } : {}),
                ...(guestEmail ? { email: guestEmail } : {}),
                ...(guestPhone ? { phone: guestPhone } : {}),
                ...(customerId ? { customer_id: customerId } : {}),
                ...(activeCity ? { city: activeCity } : {}),
                ...(activeCountry ? { country: activeCountry } : {}),
                ...(activeCheckin ? { checkin: activeCheckin } : {}),
                ...(activeCheckout ? { checkout: activeCheckout } : {}),
                ...(activeRooms !== undefined ? { rooms: activeRooms } : {}),
                ...(activeAdults !== undefined ? { adults: activeAdults } : {}),
                ...(activeChildren !== undefined ? { children: activeChildren } : {}),
            };

            const headers: Record<string, string> = {
                'Content-Type': 'application/json',
                ...(authToken ? { Authorization: `Bearer ${authToken}` } : {}),
            };

            const response = await fetch(`${cleanUrl}/chat`, {
                method: 'POST',
                headers,
                body: JSON.stringify(payload),
            });

            if (!response.ok) {
                throw new Error(`Server returned HTTP ${response.status}`);
            }

            const data = await response.json();
            if (soundEnabled) audioNotifier.playReceive();

            const hotelsArr: HotelCardData[] = Array.isArray(data.hotels) ? data.hotels : [];
            const sourcesArr: ChatSource[] = Array.isArray(data.sources) ? data.sources : [];

            const doneSteps: string[] | undefined =
                hotelsArr.length > 0
                    ? [
                        activeCity ? `Search criteria set for ${activeCity}` : 'Search criteria set for hotels',
                        'Hotels & live pricing checked',
                        `${hotelsArr.length} hotel option${hotelsArr.length > 1 ? 's' : ''} ready`,
                    ]
                    : sourcesArr.length > 0
                        ? [
                            'Understanding your request',
                            'Checked verified JusBid records',
                            'Response ready',
                        ]
                        : undefined;

            const botMsg: ChatMessage = {
                id: `b-${Date.now()}`,
                sender: 'bot',
                text: data.answer || 'Thank you for contacting JusBid Concierge.',
                timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
                steps: doneSteps,
                suggestions: Array.isArray(data.suggestions) ? data.suggestions : [],
                hotels: hotelsArr,
                sources: sourcesArr,
                escalation: Boolean(data.escalation_recommended),
            };

            setMessages((prev) => [...prev, botMsg]);
        } catch (err) {
            console.error('Chat error:', err);
            const fallbackMsg: ChatMessage = {
                id: `b-err-${Date.now()}`,
                sender: 'bot',
                text: `I'm having trouble connecting to the JusBid service at ${apiUrl}. Please check if the server is running or click 'Quick Call' for immediate help.`,
                timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
                sources: [],
                escalation: true,
            };
            setMessages((prev) => [...prev, fallbackMsg]);
        } finally {
            setIsLoading(false);
            setTimeout(() => inputRef.current?.focus(), 50);
        }
    };

    const handleCopy = (id: string, text: string) => {
        if (navigator?.clipboard?.writeText) {
            navigator.clipboard.writeText(text).then(() => {
                setCopiedId(id);
                setTimeout(() => setCopiedId(null), 2000);
            });
        }
    };

    const handleClearChat = () => {
        setMessages([]);
    };

    const handleQuickCallSubmit = (e: React.FormEvent) => {
        e.preventDefault();
        if (!quickCallForm.name || !quickCallForm.phone) return;

        setQuickCallSuccess(true);
        setTimeout(() => {
            setShowQuickCall(false);
            setQuickCallSuccess(false);
            const guestName = quickCallForm.name;
            const guestPhoneNum = quickCallForm.phone;
            setQuickCallForm({ name: '', phone: '', topic: '' });

            setMessages((prev) => [
                ...prev,
                {
                    id: `b-call-${Date.now()}`,
                    sender: 'bot',
                    text: `Callback scheduled for **${guestName}**! Our concierge specialist will call you at **${guestPhoneNum}** within 5 minutes.`,
                    timestamp: 'Just now',
                    sources: [],
                    escalation: false,
                },
            ]);
        }, 1600);
    };

    const renderInlineBold = (text: string) => {
        const parts = text.split(/(\*\*.*?\*\*)/g);
        return parts.map((part, idx) => {
            if (part.startsWith('**') && part.endsWith('**')) {
                return (
                    <strong key={idx} style={{ color: '#0f172a', fontWeight: 600 }}>
                        {part.slice(2, -2)}
                    </strong>
                );
            }
            return <React.Fragment key={idx}>{part}</React.Fragment>;
        });
    };

    // Clean left-aligned markdown renderer (handles ### headings, bullet points, bold)
    const renderFormattedText = (raw: string) => {
        if (!raw) return null;
        const lines = raw.split('\n');
        return (
            <div className="jb-formatted-text">
                {lines.map((line, lIdx) => {
                    const trimmed = line.trim();
                    if (!trimmed) {
                        return <div key={lIdx} style={{ height: '8px' }} />;
                    }
                    // Markdown headings (###, ##, #)
                    if (/^#{1,3}\s+/.test(trimmed)) {
                        const headingText = trimmed.replace(/^#{1,3}\s+/, '');
                        return (
                            <div key={lIdx} className="jb-md-heading">
                                {renderInlineBold(headingText)}
                            </div>
                        );
                    }
                    // Bullet items (-, *, •)
                    if (/^([-*•])\s+/.test(trimmed)) {
                        const bulletBody = trimmed.replace(/^([-*•])\s+/, '');
                        return (
                            <div key={lIdx} className="jb-md-bullet">
                                <span className="jb-bullet-dot">•</span>
                                <span>{renderInlineBold(bulletBody)}</span>
                            </div>
                        );
                    }
                    return (
                        <div key={lIdx} className="jb-md-para">
                            {renderInlineBold(trimmed)}
                        </div>
                    );
                })}
            </div>
        );
    };

    const showWelcomeScreen = messages.length === 0 && !isLoading;

    return (
        <div className={`jb-widget-root ${mode}`}>
            <style>{`
        .jb-widget-root {
          font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Plus Jakarta Sans", Helvetica, Arial, sans-serif;
          color: #1e293b;
          box-sizing: border-box;
          z-index: 9999;
          text-align: left;
        }
        .jb-widget-root * {
          box-sizing: border-box;
        }
        .jb-widget-root.floating {
          position: fixed;
          bottom: 24px;
          right: 24px;
        }
        .jb-widget-root.embedded {
          position: relative;
          width: 100%;
          height: 100%;
          min-height: 680px;
        }

        /* Floating Image Launcher */
        .jb-img-launcher-btn {
          width: 58px;
          height: 58px;
          padding: 0;
          border: 2px solid #ffffff;
          border-radius: 50%;
          background: #e81229;
          box-shadow: 0 10px 26px rgba(232, 18, 41, 0.4), 0 4px 10px rgba(15, 23, 42, 0.15);
          cursor: pointer;
          display: flex;
          align-items: center;
          justify-content: center;
          overflow: hidden;
          transition: transform 0.22s cubic-bezier(0.175, 0.885, 0.32, 1.275), box-shadow 0.22s ease;
          outline: none;
          animation: jbBtnPop 0.24s cubic-bezier(0.16, 1, 0.3, 1);
        }
        .jb-img-launcher-btn:hover {
          transform: translateY(-2px) scale(1.06);
          box-shadow: 0 14px 30px rgba(232, 18, 41, 0.5);
        }
        .jb-img-launcher-btn img {
          width: 100%;
          height: 100%;
          object-fit: cover;
          display: block;
          border-radius: 50%;
        }

        /* Floating Close Circle Button (Bottom-Right, exact same size & match as launcher) */
        .jb-launcher-close-btn {
          width: 58px;
          height: 58px;
          padding: 0;
          border-radius: 50%;
          background: #e81229;
          border: 2px solid #ffffff;
          color: #ffffff;
          box-shadow: 0 10px 26px rgba(232, 18, 41, 0.4), 0 4px 10px rgba(15, 23, 42, 0.15);
          cursor: pointer;
          display: flex;
          align-items: center;
          justify-content: center;
          transition: transform 0.22s cubic-bezier(0.175, 0.885, 0.32, 1.275), background 0.2s ease, box-shadow 0.22s ease;
          outline: none;
        }
        .jb-launcher-close-btn:hover {
          transform: translateY(-2px) scale(1.06);
          background: #d10f24;
          box-shadow: 0 14px 30px rgba(232, 18, 41, 0.5);
        }

        /* Main Spacious Window (JusBid Website Theme) */
        .jb-window {
          background: linear-gradient(180deg, #f1f5fe 0%, #f8fafc 24%, #ffffff 100%);
          border: 1px solid #dbe3f0;
          box-shadow: 0 24px 55px -12px rgba(11, 34, 83, 0.28), 0 8px 20px -4px rgba(11, 34, 83, 0.1);
          display: flex;
          flex-direction: column;
          overflow: hidden;
          position: relative;
        }
        .jb-widget-root.floating .jb-window {
          position: fixed;
          bottom: 88px;
          right: 24px;
          width: min(460px, calc(100vw - 32px));
          height: min(680px, calc(100vh - 112px));
          border-radius: 26px;
          transform-origin: bottom right;
          animation: jbOpenSpring 0.32s cubic-bezier(0.16, 1, 0.3, 1) forwards;
        }
        .jb-widget-root.floating .jb-window.closing {
          animation: jbCloseSpring 0.22s cubic-bezier(0.4, 0, 1, 1) forwards;
          pointer-events: none;
        }
        .jb-widget-root.embedded .jb-window {
          width: 100%;
          height: 100%;
          min-height: 680px;
          border-radius: 24px;
        }
        @keyframes jbOpenSpring {
          from { opacity: 0; transform: translateY(24px) scale(0.88); }
          to { opacity: 1; transform: translateY(0) scale(1); }
        }
        @keyframes jbCloseSpring {
          from { opacity: 1; transform: translateY(0) scale(1); }
          to { opacity: 0; transform: translateY(20px) scale(0.88); }
        }
        @keyframes jbBtnPop {
          from { opacity: 0; transform: scale(0.75) rotate(-12deg); }
          to { opacity: 1; transform: scale(1) rotate(0deg); }
        }
        .jb-launcher-close-btn,
        .jb-pill-launcher-btn {
          animation: jbBtnPop 0.24s cubic-bezier(0.16, 1, 0.3, 1);
        }

        /* Minimalist Top Bar */
        .jb-topbar {
          padding: 14px 16px 10px 16px;
          display: flex;
          align-items: center;
          justify-content: space-between;
          border-bottom: 1px solid #e5eaf3;
          background: rgba(255, 255, 255, 0.85);
          backdrop-filter: blur(8px);
          position: relative;
          z-index: 20;
        }
        .jb-topbar-left {
          display: flex;
          align-items: center;
          gap: 10px;
        }
        .jb-topbar-actions {
          display: flex;
          align-items: center;
          gap: 6px;
        }
        .jb-circle-btn {
          width: 34px;
          height: 34px;
          border-radius: 50%;
          background: #ffffff;
          border: 1px solid #e2e8f0;
          color: #0b2253;
          display: flex;
          align-items: center;
          justify-content: center;
          cursor: pointer;
          box-shadow: 0 2px 6px rgba(11, 34, 83, 0.06);
          transition: background 0.15s, color 0.15s, border-color 0.15s, transform 0.15s;
        }
        .jb-circle-btn:hover {
          background: #f1f5fe;
          border-color: #cbd5e1;
          transform: scale(1.05);
        }
        .jb-circle-btn.call-btn {
          color: #e11d48;
          border-color: #fecdd3;
          background: #fff1f2;
        }
        .jb-circle-btn.call-btn:hover {
          background: #e11d48;
          color: #ffffff;
          border-color: #e11d48;
        }
        .jb-brand-center {
          display: flex;
          align-items: center;
          gap: 6px;
        }
        .jb-brand-title {
          font-size: 18px;
          font-weight: 800;
          color: #0b2253;
          letter-spacing: -0.4px;
        }
        .jb-status-dot {
          width: 7px;
          height: 7px;
          border-radius: 50%;
          margin-left: 2px;
        }
        .jb-status-dot.online { background: #10b981; }
        .jb-status-dot.offline { background: #ef4444; }
        .jb-status-dot.checking { background: #f59e0b; }

        /* Scrollable Chat Body */
        .jb-body {
          flex: 1;
          overflow-y: auto;
          padding: 12px 18px 16px 20px;
          display: flex;
          flex-direction: column;
          gap: 16px;
          scrollbar-width: thin;
          scrollbar-color: #cbd5e1 transparent;
        }
        .jb-body::-webkit-scrollbar {
          width: 5px;
        }
        .jb-body::-webkit-scrollbar-track {
          background: transparent;
          margin: 8px 0;
        }
        .jb-body::-webkit-scrollbar-thumb {
          background: #cbd5e1;
          border-radius: 999px;
        }
        .jb-body::-webkit-scrollbar-thumb:hover {
          background: #94a3b8;
        }

        /* Welcome Screen */
        .jb-welcome-screen {
          padding-top: 12px;
          display: flex;
          flex-direction: column;
        }
        .jb-welcome-heading {
          font-size: 30px;
          font-weight: 800;
          color: #0f172a;
          margin: 0 0 10px 0;
          letter-spacing: -0.6px;
          display: flex;
          align-items: center;
          gap: 6px;
        }
        .jb-welcome-name {
          color: #e11d48;
        }
        .jb-welcome-sub {
          font-size: 14.5px;
          line-height: 1.55;
          color: #334155;
          margin: 0 0 24px 0;
        }
        .jb-try-label {
          font-size: 12.5px;
          font-weight: 600;
          color: #64748b;
          margin-bottom: 12px;
        }
        .jb-prompt-list {
          display: flex;
          flex-direction: column;
          gap: 10px;
        }
        .jb-prompt-card {
          background: #ffffff;
          border: 1px solid #e2e8f0;
          border-radius: 16px;
          padding: 13px 15px;
          display: flex;
          align-items: center;
          gap: 14px;
          cursor: pointer;
          text-align: left;
          box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
          transition: transform 0.16s, border-color 0.16s, box-shadow 0.16s;
        }
        .jb-prompt-card:hover {
          transform: translateY(-1px);
          border-color: #fda4af;
          box-shadow: 0 6px 16px rgba(225, 29, 72, 0.08);
        }
        .jb-prompt-icon-box {
          width: 38px;
          height: 38px;
          border-radius: 10px;
          background: #fff1f2;
          display: flex;
          align-items: center;
          justify-content: center;
          flex-shrink: 0;
        }
        .jb-prompt-text {
          font-size: 14px;
          font-weight: 500;
          color: #1e293b;
          line-height: 1.4;
        }

        /* User & Bot Messages */
        .jb-msg-row {
          display: flex;
          flex-direction: column;
          width: 100%;
        }
        .jb-msg-row.user {
          align-items: flex-end;
        }
        .jb-msg-row.bot {
          align-items: flex-start;
        }
        .jb-user-pill {
          background: #0b2253;
          border: 1px solid #0b2253;
          color: #ffffff;
          padding: 11px 16px;
          border-radius: 18px 18px 4px 18px;
          font-size: 14px;
          line-height: 1.45;
          max-width: 82%;
          text-align: left;
          box-shadow: 0 2px 6px rgba(11, 34, 83, 0.14);
        }
        .jb-bot-brand-tag {
          display: flex;
          align-items: center;
          gap: 5px;
          font-size: 14px;
          font-weight: 800;
          color: #0b2253;
          margin-bottom: 6px;
        }
        .jb-bot-content {
          width: 100%;
          text-align: left;
          color: #1e293b;
          font-size: 14px;
          line-height: 1.6;
        }

        /* Clean Formatted Text */
        .jb-formatted-text {
          text-align: left;
        }
        .jb-md-heading {
          font-size: 14.5px;
          font-weight: 700;
          color: #0f172a;
          margin: 10px 0 4px 0;
        }
        .jb-md-para {
          margin-bottom: 4px;
        }
        .jb-md-bullet {
          display: flex;
          align-items: flex-start;
          gap: 8px;
          margin: 3px 0 3px 4px;
        }
        .jb-bullet-dot {
          color: #e11d48;
          font-weight: 700;
          line-height: 1.5;
        }

        /* Horizontal Scrollable Hotel Carousel */
        .jb-hotels-grid {
          display: flex;
          flex-direction: row;
          overflow-x: auto;
          gap: 12px;
          margin-top: 12px;
          padding: 4px 2px 10px 2px;
          scroll-snap-type: x mandatory;
          scrollbar-width: thin;
          scrollbar-color: #cbd5e1 transparent;
          width: 100%;
        }
        .jb-hotels-grid::-webkit-scrollbar {
          height: 6px;
        }
        .jb-hotels-grid::-webkit-scrollbar-thumb {
          background: #cbd5e1;
          border-radius: 999px;
        }
        .jb-hotel-card {
          min-width: 255px;
          max-width: 265px;
          flex-shrink: 0;
          scroll-snap-align: start;
          background: #ffffff;
          border: 1px solid #e2e8f0;
          border-radius: 16px;
          padding: 14px;
          box-shadow: 0 3px 10px rgba(15, 23, 42, 0.05);
          display: flex;
          flex-direction: column;
          justify-content: space-between;
          transition: transform 0.16s ease, box-shadow 0.16s ease;
        }
        .jb-hotel-card:hover {
          transform: translateY(-2px);
          box-shadow: 0 8px 18px rgba(79, 70, 229, 0.1);
        }
        .jb-hotel-top {
          display: flex;
          justify-content: space-between;
          align-items: flex-start;
          gap: 8px;
        }
        .jb-hotel-name {
          font-size: 14px;
          font-weight: 700;
          color: #0f172a;
        }
        .jb-hotel-star {
          font-size: 11px;
          font-weight: 700;
          background: #fef3c7;
          color: #b45309;
          padding: 2px 7px;
          border-radius: 6px;
          white-space: nowrap;
        }
        .jb-hotel-sub {
          font-size: 12px;
          color: #64748b;
          margin-top: 3px;
        }
        .jb-hotel-pricing {
          display: flex;
          align-items: center;
          flex-wrap: wrap;
          gap: 8px;
          margin-top: 8px;
        }
        .jb-price-main {
          font-size: 14px;
          font-weight: 700;
          color: #0f172a;
        }
        .jb-bid-pill {
          font-size: 11.5px;
          font-weight: 600;
          background: #ecfdf5;
          color: #047857;
          border: 1px solid #a7f3d0;
          padding: 2px 8px;
          border-radius: 999px;
        }
        .jb-hotel-amenities {
          display: flex;
          flex-wrap: wrap;
          gap: 5px;
          margin-top: 8px;
        }
        .jb-amenity-tag {
          font-size: 11px;
          background: #f1f5f9;
          color: #475569;
          padding: 2px 8px;
          border-radius: 6px;
        }

        /* "Working on your request..." & "Done!" Step Cards */
        .jb-working-card {
          background: #ffffff;
          border: 1px solid #e2e8f0;
          border-radius: 16px;
          padding: 14px 16px;
          width: 100%;
          box-shadow: 0 4px 12px rgba(15, 23, 42, 0.05);
          margin-bottom: 10px;
        }
        .jb-working-header {
          display: flex;
          align-items: center;
          justify-content: space-between;
          font-size: 14px;
          font-weight: 700;
          color: #0f172a;
          cursor: pointer;
          user-select: none;
        }
        .jb-working-title-left {
          display: flex;
          align-items: center;
          gap: 8px;
        }
        .jb-sparkle-pulse {
          display: inline-flex;
          animation: jbSparklePulse 1.4s infinite ease-in-out;
        }
        @keyframes jbSparklePulse {
          0%, 100% { transform: scale(1) rotate(0deg); opacity: 1; }
          50% { transform: scale(1.18) rotate(12deg); opacity: 0.75; }
        }
        .jb-steps-box {
          background: #f8fafc;
          border: 1px solid #f1f5f9;
          border-radius: 12px;
          padding: 8px 12px;
          margin-top: 10px;
          display: flex;
          flex-direction: column;
          gap: 6px;
        }
        .jb-step-row {
          display: flex;
          align-items: center;
          justify-content: space-between;
          font-size: 13px;
          color: #475569;
          padding: 3px 0;
        }
        .jb-step-row.active {
          color: #0f172a;
          font-weight: 600;
        }
        .jb-step-row.done {
          color: #334155;
        }
        .jb-step-left {
          display: flex;
          align-items: center;
          gap: 8px;
        }
        .jb-step-spinner {
          width: 14px;
          height: 14px;
          border: 2px solid #c7d2fe;
          border-top-color: #4f46e5;
          border-radius: 50%;
          animation: jbSpin 0.8s linear infinite;
          flex-shrink: 0;
        }
        @keyframes jbSpin {
          to { transform: rotate(360deg); }
        }
        .jb-working-subtext {
          font-size: 12px;
          color: #64748b;
          margin-left: 22px;
          line-height: 1.45;
        }

        /* Follow-up Suggestion Chips */
        .jb-suggestions-row {
          display: flex;
          flex-wrap: wrap;
          gap: 7px;
          margin-top: 12px;
        }
        .jb-suggestion-chip {
          background: #ffffff;
          border: 1px solid #cbd5e1;
          color: #0b2253;
          padding: 6px 12px;
          border-radius: 999px;
          font-size: 12px;
          font-weight: 600;
          cursor: pointer;
          transition: all 0.16s ease;
          box-shadow: 0 1px 3px rgba(11, 34, 83, 0.06);
        }
        .jb-suggestion-chip:hover {
          background: #fff1f2;
          border-color: #e11d48;
          color: #e11d48;
          transform: translateY(-1px);
        }

        /* Meta & Escalation */
        .jb-meta-row {
          display: flex;
          align-items: center;
          gap: 10px;
          margin-top: 6px;
          font-size: 11px;
          color: #94a3b8;
        }
        .jb-copy-btn {
          background: none;
          border: none;
          padding: 0;
          color: #64748b;
          font-size: 11px;
          cursor: pointer;
        }
        .jb-copy-btn:hover { color: #4f46e5; }

        .jb-escalate-box {
          margin-top: 10px;
          background: #fffbeb;
          border: 1px solid #fde68a;
          border-radius: 12px;
          padding: 10px 12px;
          color: #92400e;
          font-size: 12.5px;
        }
        .jb-escalate-btn {
          margin-top: 8px;
          background: #d97706;
          color: #ffffff;
          border: none;
          padding: 6px 12px;
          border-radius: 8px;
          font-size: 12px;
          font-weight: 600;
          cursor: pointer;
        }

        /* Elevated Bottom Input Card */
        .jb-footer {
          padding: 10px 16px 16px 16px;
          background: transparent;
        }
        .jb-input-card {
          background: #ffffff;
          border: 1px solid #e2e8f0;
          border-radius: 22px;
          padding: 12px 14px;
          box-shadow: 0 8px 24px rgba(15, 23, 42, 0.08);
          display: flex;
          flex-direction: column;
          gap: 8px;
          transition: border-color 0.15s, box-shadow 0.15s;
        }
        .jb-input-card:focus-within {
          border-color: #0b2253;
          box-shadow: 0 10px 28px rgba(11, 34, 83, 0.12);
        }
        .jb-input-field {
          width: 100%;
          border: none;
          background: transparent;
          outline: none;
          font-size: 14.5px;
          color: #0f172a;
          padding: 2px 2px;
        }
        .jb-input-field::placeholder {
          color: #94a3b8;
        }
        .jb-input-actions {
          display: flex;
          align-items: center;
          justify-content: flex-end;
          gap: 8px;
        }
        .jb-mic-btn {
          background: transparent;
          border: none;
          width: 34px;
          height: 34px;
          border-radius: 50%;
          cursor: pointer;
          display: flex;
          align-items: center;
          justify-content: center;
          color: #64748b;
          transition: all 0.2s ease;
        }
        .jb-mic-btn:hover {
          background: #f1f5f9;
          color: #4f46e5;
        }
        .jb-mic-btn.listening {
          background: #fee2e2;
          color: #ef4444;
          animation: jbPulseRed 1.2s infinite ease-in-out;
        }
        @keyframes jbPulseRed {
          0% { transform: scale(1); }
          50% { transform: scale(1.08); }
          100% { transform: scale(1); }
        }
        .jb-send-circle-btn {
          width: 34px;
          height: 34px;
          border-radius: 50%;
          border: none;
          background: #e11d48;
          color: #ffffff;
          display: flex;
          align-items: center;
          justify-content: center;
          cursor: pointer;
          transition: background 0.15s, transform 0.15s;
        }
        .jb-send-circle-btn:disabled {
          background: #cbd5e1;
          cursor: not-allowed;
        }
        .jb-send-circle-btn:not(:disabled):hover {
          background: #be123c;
          transform: scale(1.05);
        }

        /* Quick Call Modal (JusBid Theme) */
        .jb-modal-overlay {
          position: absolute;
          inset: 0;
          background: rgba(11, 34, 83, 0.45);
          backdrop-filter: blur(5px);
          display: flex;
          align-items: center;
          justify-content: center;
          padding: 20px;
          z-index: 50;
        }
        .jb-modal-card {
          background: #ffffff;
          border: 1px solid #e2e8f0;
          border-radius: 22px;
          padding: 22px;
          width: 100%;
          max-width: 350px;
          box-shadow: 0 24px 48px -12px rgba(11, 34, 83, 0.28);
          animation: jbOpenSpring 0.24s cubic-bezier(0.16, 1, 0.3, 1);
        }
        .jb-modal-header {
          display: flex;
          align-items: center;
          gap: 12px;
          margin-bottom: 8px;
        }
        .jb-modal-icon-badge {
          width: 40px;
          height: 40px;
          border-radius: 12px;
          background: #fff1f2;
          color: #e81229;
          display: flex;
          align-items: center;
          justify-content: center;
          flex-shrink: 0;
        }
        .jb-modal-card h4 {
          margin: 0;
          font-size: 16.5px;
          font-weight: 800;
          color: #0b2253;
        }
        .jb-modal-sub {
          margin: 2px 0 0 0;
          font-size: 12px;
          color: #64748b;
          line-height: 1.4;
        }
        .jb-modal-divider {
          height: 1px;
          background: #f1f5f9;
          margin: 14px 0;
        }
        .jb-form-group {
          margin-bottom: 12px;
        }
        .jb-form-label {
          display: block;
          font-size: 12px;
          font-weight: 600;
          color: #0b2253;
          margin-bottom: 5px;
        }
        .jb-form-input {
          width: 100%;
          padding: 10px 12px;
          font-size: 13.5px;
          color: #0f172a;
          background: #f8fafc;
          border: 1.5px solid #e2e8f0;
          border-radius: 12px;
          outline: none;
          transition: border-color 0.15s, background 0.15s, box-shadow 0.15s;
        }
        .jb-form-input::placeholder {
          color: #94a3b8;
        }
        .jb-form-input:focus {
          border-color: #0b2253;
          background: #ffffff;
          box-shadow: 0 0 0 3px rgba(11, 34, 83, 0.08);
        }
        .jb-modal-btns {
          display: flex;
          gap: 10px;
          margin-top: 18px;
        }
        .jb-modal-cancel {
          flex: 1;
          background: #f1f5fe;
          border: 1px solid #dbe3f0;
          padding: 10px;
          border-radius: 12px;
          font-size: 13px;
          font-weight: 600;
          color: #0b2253;
          cursor: pointer;
          transition: background 0.15s;
        }
        .jb-modal-cancel:hover {
          background: #e2e8f0;
        }
        .jb-modal-submit {
          flex: 1.8;
          background: #e81229;
          border: none;
          padding: 10px 14px;
          border-radius: 12px;
          font-size: 13px;
          font-weight: 700;
          color: #ffffff;
          cursor: pointer;
          display: flex;
          align-items: center;
          justify-content: center;
          gap: 6px;
          box-shadow: 0 4px 12px rgba(232, 18, 41, 0.28);
          transition: background 0.15s, transform 0.15s;
        }
        .jb-modal-submit:hover {
          background: #d10f24;
          transform: translateY(-1px);
        }
      `}</style>

            {/* Floating Launcher / Close Button at Bottom-Right */}
            {mode === 'floating' && (
                (isOpen && !isClosing) ? (
                    <button
                        className="jb-launcher-close-btn"
                        onClick={handleClose}
                        title="Close Chat"
                        aria-label="Close Chat"
                    >
                        <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
                            <line x1="18" y1="6" x2="6" y2="18"></line>
                            <line x1="6" y1="6" x2="18" y2="18"></line>
                        </svg>
                    </button>
                ) : (
                    <button
                        className="jb-img-launcher-btn"
                        onClick={handleOpen}
                        title="Chat with JusBid AI"
                        aria-label="Open JusBid AI Assistant"
                    >
                        <img src={launcherIcon} alt="JusBid AI Assistant" />
                    </button>
                )
            )}

            {/* Main Chat Window */}
            {isOpen && (
                <div className={`jb-window ${isClosing ? 'closing' : ''}`}>
                    {/* Top Bar (Brand and Direct Action Buttons) */}
                    <div className="jb-topbar">
                        <div className="jb-topbar-left">
                            <div className="jb-brand-center">
                                <span className="jb-brand-title">{title}</span>
                                <SparkleIcon size={16} />
                                <span
                                    className={`jb-status-dot ${serverStatus}`}
                                    title={serverStatus === 'online' ? 'Connected' : serverStatus === 'checking' ? 'Connecting...' : 'Offline'}
                                />
                            </div>
                        </div>

                        <div className="jb-topbar-actions">
                            {/* Request Quick Call Button */}
                            <button
                                className="jb-circle-btn call-btn"
                                onClick={() => setShowQuickCall(true)}
                                title="Request Quick Call"
                                aria-label="Request Quick Call"
                            >
                                <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2">
                                    <path d="M22 16.92v3a2 2 0 0 1-2.18 2 19.79 19.79 0 0 1-8.63-3.07 19.5 19.5 0 0 1-6-6 19.79 19.79 0 0 1-3.07-8.67A2 2 0 0 1 4.11 2h3a2 2 0 0 1 2 1.72 12.84 12.84 0 0 0 .7 2.81 2 2 0 0 1-.45 2.11L8.09 9.91a16 16 0 0 0 6 6l1.27-1.27a2 2 0 0 1 2.11-.45 12.84 12.84 0 0 0 2.81.7A2 2 0 0 1 22 16.92z"></path>
                                </svg>
                            </button>

                            {/* Mute / Unmute Chimes Button */}
                            <button
                                className="jb-circle-btn"
                                onClick={() => setSoundEnabled(!soundEnabled)}
                                title={soundEnabled ? 'Mute Sound' : 'Enable Sound'}
                                aria-label={soundEnabled ? 'Mute Sound' : 'Enable Sound'}
                            >
                                {soundEnabled ? (
                                    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2">
                                        <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"></polygon>
                                        <path d="M19.07 4.93a10 10 0 0 1 0 14.14M15.54 8.46a5 5 0 0 1 0 7.07"></path>
                                    </svg>
                                ) : (
                                    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2">
                                        <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"></polygon>
                                        <line x1="23" y1="9" x2="17" y2="15"></line>
                                        <line x1="17" y1="9" x2="23" y2="15"></line>
                                    </svg>
                                )}
                            </button>

                            {/* New Chat Button */}
                            <button
                                className="jb-circle-btn"
                                onClick={handleClearChat}
                                title="New Chat"
                                aria-label="New Chat"
                            >
                                <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2">
                                    <polyline points="1 4 1 10 7 10"></polyline>
                                    <polyline points="23 20 23 14 17 14"></polyline>
                                    <path d="M20.49 9A9 9 0 0 0 5.64 5.64L1 10m22 4l-4.64 4.36A9 9 0 0 1 3.51 15"></path>
                                </svg>
                            </button>
                        </div>
                    </div>

                    {/* Chat Body */}
                    <div className="jb-body">
                        {showWelcomeScreen ? (
                            <div className="jb-welcome-screen">
                                <h2 className="jb-welcome-heading">
                                    Hi, <span className="jb-welcome-name">{userName}</span>
                                    <SparkleIcon size={24} />
                                </h2>
                                <p className="jb-welcome-sub">
                                    Meet JusBid Concierge, your online AI assistant. I can help you find the perfect stay, check live prices &amp; quick-bids, or assist with your booking!
                                </p>

                                <div className="jb-try-label">You may try asking</div>
                                <div className="jb-prompt-list">
                                    {suggestedPrompts.map((prompt, idx) => (
                                        <button
                                            key={idx}
                                            className="jb-prompt-card"
                                            onClick={() => handleSend(prompt)}
                                        >
                                            <HotelPromptIcon />
                                            <span className="jb-prompt-text">{prompt}</span>
                                        </button>
                                    ))}
                                </div>
                            </div>
                        ) : (
                            <>
                                {messages.map((m) => (
                                    <div key={m.id} className={`jb-msg-row ${m.sender}`}>
                                        {m.sender === 'user' ? (
                                            <div className="jb-user-pill">{m.text}</div>
                                        ) : (
                                            <div className="jb-bot-content">
                                                <div className="jb-bot-brand-tag">
                                                    <span>{title}</span>
                                                    <SparkleIcon size={14} />
                                                </div>

                                                {/* Collapsible "Done! Here's what I've put together!" Summary Card */}
                                                {m.steps && m.steps.length > 0 && (
                                                    <div className="jb-working-card">
                                                        <div
                                                            className="jb-working-header"
                                                            onClick={() =>
                                                                setExpandedSteps((prev) => ({
                                                                    ...prev,
                                                                    [m.id]: !(prev[m.id] ?? false),
                                                                }))
                                                            }
                                                        >
                                                            <div className="jb-working-title-left">
                                                                <SparkleIcon size={16} />
                                                                <span>Done! Here&apos;s what I&apos;ve put together!</span>
                                                            </div>
                                                            <span style={{ fontSize: 12, color: '#64748b' }}>
                                                                {(expandedSteps[m.id] ?? false) ? '▲' : '▼'}
                                                            </span>
                                                        </div>
                                                        {(expandedSteps[m.id] ?? false) && (
                                                            <div className="jb-steps-box">
                                                                {m.steps.map((step, sIdx) => (
                                                                    <div key={sIdx} className="jb-step-row done">
                                                                        <div className="jb-step-left">
                                                                            <span style={{ color: '#10b981', fontWeight: 700 }}>✓</span>
                                                                            <span>{step}</span>
                                                                        </div>
                                                                    </div>
                                                                ))}
                                                            </div>
                                                        )}
                                                    </div>
                                                )}

                                                {renderFormattedText(m.text)}

                                                {/* Structured Hotel Cards */}
                                                {m.hotels && m.hotels.length > 0 && (
                                                    <div className="jb-hotels-grid">
                                                        {m.hotels.map((h, hIdx) => (
                                                            <div key={h.hotel_id || hIdx} className="jb-hotel-card">
                                                                <div className="jb-hotel-top">
                                                                    <div className="jb-hotel-name">{h.name}</div>
                                                                    {h.star_rating ? (
                                                                        <span className="jb-hotel-star">★ {h.star_rating}-Star</span>
                                                                    ) : null}
                                                                </div>
                                                                <div className="jb-hotel-sub">
                                                                    {[h.city, h.room_name, h.rate_plan].filter(Boolean).join(' • ')}
                                                                </div>
                                                                {(h.actual_price || h.bid_price) && (
                                                                    <div className="jb-hotel-pricing">
                                                                        {h.actual_price ? (
                                                                            <span className="jb-price-main">₹{h.actual_price}/night</span>
                                                                        ) : null}
                                                                        {h.bid_price ? (
                                                                            <span className="jb-bid-pill">
                                                                                Quick-Bid ₹{h.bid_price}
                                                                                {h.discount_percentage ? ` (${h.discount_percentage}% off)` : ''}
                                                                            </span>
                                                                        ) : null}
                                                                    </div>
                                                                )}
                                                                {h.amenities && h.amenities.length > 0 && (
                                                                    <div className="jb-hotel-amenities">
                                                                        {h.amenities.map((am, aIdx) => (
                                                                            <span key={aIdx} className="jb-amenity-tag">{am}</span>
                                                                        ))}
                                                                    </div>
                                                                )}
                                                            </div>
                                                        ))}
                                                    </div>
                                                )}

                                                {m.escalation && (
                                                    <div className="jb-escalate-box">
                                                        <div>Need help from a live concierge? Request an instant callback.</div>
                                                        <button
                                                            className="jb-escalate-btn"
                                                            onClick={() => {
                                                                setQuickCallForm((prev) => ({ ...prev, topic: 'Support Chat Escalation' }));
                                                                setShowQuickCall(true);
                                                            }}
                                                        >
                                                            📞 Request Quick Call
                                                        </button>
                                                    </div>
                                                )}

                                                {/* Follow-up Suggestions at the end of conversation */}
                                                {m.suggestions && m.suggestions.length > 0 && messages[messages.length - 1]?.id === m.id && !isLoading && (
                                                    <div className="jb-suggestions-row">
                                                        {m.suggestions.map((sug, sIdx) => (
                                                            <button
                                                                key={sIdx}
                                                                className="jb-suggestion-chip"
                                                                onClick={() => handleSend(sug)}
                                                            >
                                                                {sug}
                                                            </button>
                                                        ))}
                                                    </div>
                                                )}

                                                <div className="jb-meta-row">
                                                    <span>{m.timestamp}</span>
                                                    <button className="jb-copy-btn" onClick={() => handleCopy(m.id, m.text)}>
                                                        {copiedId === m.id ? '✓ Copied' : 'Copy'}
                                                    </button>
                                                </div>
                                            </div>
                                        )}
                                    </div>
                                ))}

                                {/* Animated Context-Aware Live Thinking & Searching Card */}
                                {isLoading && (() => {
                                    const copy = LOADING_COPY[loadingContext];
                                    return (
                                        <div className="jb-msg-row bot">
                                            <div className="jb-bot-brand-tag">
                                                <span>{title}</span>
                                                <span className="jb-sparkle-pulse">
                                                    <SparkleIcon size={14} />
                                                </span>
                                            </div>
                                            <div className="jb-working-card">
                                                <div className="jb-working-header" style={{ cursor: 'default' }}>
                                                    <div className="jb-working-title-left">
                                                        <span className="jb-sparkle-pulse">
                                                            <SparkleIcon size={16} />
                                                        </span>
                                                        <span>{copy.titles[thinkingStep] || copy.titles[0]}</span>
                                                    </div>
                                                </div>
                                                <div className="jb-steps-box">
                                                    <div className={`jb-step-row ${thinkingStep === 0 ? 'active' : 'done'}`}>
                                                        <div className="jb-step-left">
                                                            {thinkingStep === 0 ? (
                                                                <span className="jb-step-spinner" />
                                                            ) : (
                                                                <span style={{ color: '#10b981', fontWeight: 700 }}>✓</span>
                                                            )}
                                                            <span>{copy.steps[0]}</span>
                                                        </div>
                                                    </div>

                                                    {thinkingStep >= 1 && (
                                                        <div className={`jb-step-row ${thinkingStep === 1 ? 'active' : 'done'}`}>
                                                            <div className="jb-step-left">
                                                                {thinkingStep === 1 ? (
                                                                    <span className="jb-step-spinner" />
                                                                ) : (
                                                                    <span style={{ color: '#10b981', fontWeight: 700 }}>✓</span>
                                                                )}
                                                                <span>{copy.steps[1]}</span>
                                                            </div>
                                                        </div>
                                                    )}

                                                    {thinkingStep >= 2 && (
                                                        <div className="jb-step-row active">
                                                            <div className="jb-step-left">
                                                                <span className="jb-step-spinner" />
                                                                <span>{copy.steps[2]}</span>
                                                            </div>
                                                        </div>
                                                    )}

                                                    <div className="jb-working-subtext">{copy.subtext}</div>
                                                </div>
                                            </div>
                                        </div>
                                    );
                                })()}
                                <div ref={messagesEndRef} />
                            </>
                        )}
                    </div>

                    {/* Floating Bottom Input Card */}
                    <div className="jb-footer">
                        <form
                            onSubmit={(e) => {
                                e.preventDefault();
                                handleSend();
                            }}
                        >
                            <div className="jb-input-card">
                                <input
                                    ref={inputRef}
                                    type="text"
                                    className="jb-input-field"
                                    placeholder={isListening ? 'Listening... speak now 🎙️' : `Ask ${title} anything...`}
                                    value={inputText}
                                    onChange={(e) => setInputText(e.target.value)}
                                    disabled={isLoading}
                                />
                                <div className="jb-input-actions">
                                    <button
                                        type="button"
                                        className={`jb-mic-btn ${isListening ? 'listening' : ''}`}
                                        onClick={toggleVoiceRecognition}
                                        title={isListening ? 'Stop voice listening' : 'Speak (Voice to Text)'}
                                        aria-label="Voice input"
                                    >
                                        <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                                            <path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z"></path>
                                            <path d="M19 10v2a7 7 0 0 1-14 0v-2"></path>
                                            <line x1="12" y1="19" x2="12" y2="23"></line>
                                            <line x1="8" y1="23" x2="16" y2="23"></line>
                                        </svg>
                                    </button>
                                    <button
                                        type="submit"
                                        className="jb-send-circle-btn"
                                        disabled={isLoading || !inputText.trim()}
                                        title="Send"
                                        aria-label="Send message"
                                    >
                                        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
                                            <line x1="12" y1="19" x2="12" y2="5"></line>
                                            <polyline points="5 12 12 5 19 12"></polyline>
                                        </svg>
                                    </button>
                                </div>
                            </div>
                        </form>
                    </div>

                    {/* Quick Call Modal */}
                    {showQuickCall && (
                        <div className="jb-modal-overlay" onClick={() => setShowQuickCall(false)}>
                            <div className="jb-modal-card" onClick={(e) => e.stopPropagation()}>
                                <div className="jb-modal-header">
                                    <div className="jb-modal-icon-badge">
                                        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2">
                                            <path d="M22 16.92v3a2 2 0 0 1-2.18 2 19.79 19.79 0 0 1-8.63-3.07 19.5 19.5 0 0 1-6-6 19.79 19.79 0 0 1-3.07-8.67A2 2 0 0 1 4.11 2h3a2 2 0 0 1 2 1.72 12.84 12.84 0 0 0 .7 2.81 2 2 0 0 1-.45 2.11L8.09 9.91a16 16 0 0 0 6 6l1.27-1.27a2 2 0 0 1 2.11-.45 12.84 12.84 0 0 0 2.81.7A2 2 0 0 1 22 16.92z"></path>
                                        </svg>
                                    </div>
                                    <div>
                                        <h4>Request Quick Call</h4>
                                        <p className="jb-modal-sub">Connect with a JusBid concierge specialist in under 5 minutes.</p>
                                    </div>
                                </div>
                                <div className="jb-modal-divider" />
                                {quickCallSuccess ? (
                                    <div style={{ padding: '20px 0', textAlign: 'center', color: '#047857', fontWeight: 700, fontSize: '14px' }}>
                                        ✓ Callback scheduled! We are calling you shortly.
                                    </div>
                                ) : (
                                    <form onSubmit={handleQuickCallSubmit}>
                                        <div className="jb-form-group">
                                            <label className="jb-form-label">Full Name</label>
                                            <input
                                                required
                                                type="text"
                                                className="jb-form-input"
                                                placeholder="Enter your name"
                                                value={quickCallForm.name}
                                                onChange={(e) => setQuickCallForm({ ...quickCallForm, name: e.target.value })}
                                            />
                                        </div>
                                        <div className="jb-form-group">
                                            <label className="jb-form-label">Phone Number</label>
                                            <input
                                                required
                                                type="tel"
                                                className="jb-form-input"
                                                placeholder="+91 98765 43210"
                                                value={quickCallForm.phone}
                                                onChange={(e) => setQuickCallForm({ ...quickCallForm, phone: e.target.value })}
                                            />
                                        </div>
                                        <div className="jb-form-group">
                                            <label className="jb-form-label">Topic (Optional)</label>
                                            <input
                                                type="text"
                                                className="jb-form-input"
                                                placeholder="e.g. Udaipur hotel inquiry"
                                                value={quickCallForm.topic}
                                                onChange={(e) => setQuickCallForm({ ...quickCallForm, topic: e.target.value })}
                                            />
                                        </div>
                                        <div className="jb-modal-btns">
                                            <button type="button" className="jb-modal-cancel" onClick={() => setShowQuickCall(false)}>
                                                Cancel
                                            </button>
                                            <button type="submit" className="jb-modal-submit">
                                                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4">
                                                    <path d="M22 16.92v3a2 2 0 0 1-2.18 2 19.79 19.79 0 0 1-8.63-3.07 19.5 19.5 0 0 1-6-6 19.79 19.79 0 0 1-3.07-8.67A2 2 0 0 1 4.11 2h3a2 2 0 0 1 2 1.72 12.84 12.84 0 0 0 .7 2.81 2 2 0 0 1-.45 2.11L8.09 9.91a16 16 0 0 0 6 6l1.27-1.27a2 2 0 0 1 2.11-.45 12.84 12.84 0 0 0 2.81.7A2 2 0 0 1 22 16.92z"></path>
                                                </svg>
                                                Call Me Now
                                            </button>
                                        </div>
                                    </form>
                                )}
                            </div>
                        </div>
                    )}
                </div>
            )}
        </div>
    );
}
